from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from poke_helper.assistant.llm_advisor import OpenAIMcpCoach
from poke_helper.assistant.tactical_context import build_tactical_context
from poke_helper.capture.base import CapturedFrame, FrameSource
from poke_helper.pipeline import BattlePipeline
from poke_helper.state.battle_tracker import BattleTracker
from poke_helper.state.models import EventType
from poke_helper.state.team_store import UserPokemonBuild, UserTeam
from poke_helper.ui.server import create_app
from poke_helper.vision.frame_parser import ActiveSlotObservation, FrameObservation, FrameParser
from poke_helper.vision.roi import load_roi_profile
from poke_helper.vision.scene_classifier import SceneType, classify_scene

SINGLES_FRAMES = Path(r"C:\Users\zyr\.gemini\antigravity\brain\0fc978bf-f2b3-49f0-95c0-d978617884fa\scratch\battle_frames")
DOUBLES_FRAMES = Path(r"C:\Users\zyr\.gemini\antigravity\brain\0fc978bf-f2b3-49f0-95c0-d978617884fa\scratch\doubles_frames")


def _make_team(team_id: str, name: str, fmt: str, species: list[str]) -> UserTeam:
    return UserTeam(
        team_id=team_id,
        name=name,
        format=fmt,  # type: ignore[arg-type]
        members=[UserPokemonBuild(slot=i + 1, species=sp, moves=["守住"]) for i, sp in enumerate(species)],
    )


def test_team_activation_syncs_format_and_replaces_idle_player_team(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "battles.db",
        meta_dir=tmp_path / "meta",
        teams_path=tmp_path / "teams.json",
        llm_config_path=tmp_path / "llm.local.yaml",
    )
    client = TestClient(app)

    dubs = _make_team("team_d", "雙打隊", "doubles", ["班基拉斯", "烈咬陸鯊", "熾焰咆哮虎"])
    sgls = _make_team("team_s", "單打隊", "singles", ["皮卡丘", "卡比獸", "快龍"])

    assert client.post("/api/teams", json={**dubs.model_dump(by_alias=True), "activate": True}).status_code == 200
    snap1 = client.get("/api/status").json()
    assert snap1["session"]["format"] == "doubles"
    assert set(snap1["session"]["player_team"].keys()) == {"班基拉斯", "烈咬陸鯊", "熾焰咆哮虎"}

    assert client.post("/api/teams", json={**sgls.model_dump(by_alias=True), "activate": True}).status_code == 200
    snap2 = client.get("/api/status").json()
    assert snap2["session"]["format"] == "singles"
    assert set(snap2["session"]["player_team"].keys()) == {"皮卡丘", "卡比獸", "快龍"}


def test_format_confidence_priority_blocks_weak_hud_flip(tmp_path: Path) -> None:
    tracker = BattleTracker()
    singles_team = _make_team("team_s", "單打隊", "singles", ["皮卡丘", "卡比獸", "快龍"])
    tracker.apply_user_team(singles_team)
    assert tracker.session.format == "singles"

    # Weak COMMAND_SELECT pixel heuristic falsely says "doubles": must NOT override team-locked singles
    tracker.ingest(
        FrameObservation(
            timestamp_s=1.0,
            frame_index=1,
            scene=SceneType.COMMAND_SELECT,
            detected_format="doubles",
            detected_format_confidence="weak",
            player_active_name="皮卡丘",
            opponent_active_name="班基拉斯",
        )
    )
    assert tracker.session.format == "singles"

    # Strong evidence (e.g. 2 active slots visible or Team Preview prompt "4只") CAN update format
    tracker.ingest(
        FrameObservation(
            timestamp_s=2.0,
            frame_index=2,
            scene=SceneType.COMMAND_SELECT,
            detected_format="doubles",
            detected_format_confidence="strong",
            player_active_slots=[ActiveSlotObservation(0, "皮卡丘"), ActiveSlotObservation(1, "快龍")],
            opponent_active_slots=[ActiveSlotObservation(0, "班基拉斯"), ActiveSlotObservation(1, "烈咬陸鯊")],
        )
    )
    assert tracker.session.format == "doubles"

    # Once visually strong "doubles", a 1v1 endgame weak "singles" heuristic must NOT downgrade back to singles
    tracker.ingest(
        FrameObservation(
            timestamp_s=3.0,
            frame_index=3,
            scene=SceneType.COMMAND_SELECT,
            detected_format="singles",
            detected_format_confidence="weak",
            player_active_name="快龍",
            opponent_active_name="烈咬陸鯊",
        )
    )
    assert tracker.session.format == "doubles"


def test_llm_prompts_and_tactical_context_respect_team_format(tmp_path: Path) -> None:
    captured_messages: list[list[dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_messages.append(body["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]})

    pipe = BattlePipeline(
        db_path=tmp_path / "b.db",
        meta_dir=tmp_path / "m",
        teams_path=tmp_path / "t.json",
        llm_config_path=tmp_path / "llm.yaml",
    )
    pipe.llm_coach._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    pipe.llm_coach.save_config({"enabled": True, "base_url": "http://mock.local/v1", "model": "qwen2.5:14b"})

    s_team = _make_team("s1", "純單打", "singles", ["快龍", "烈咬陸鯊", "班基拉斯"])
    d_team = _make_team("d1", "純雙打", "doubles", ["熾焰咆哮虎", "烈咬陸鯊", "班基拉斯", "三首惡龍"])
    pipe.team_store.upsert_team(s_team, activate=True)
    pipe.bind_active_team()

    tac_s = build_tactical_context(pipe.tracker.session, pipe.advisor.build_advice(pipe.tracker.session), s_team, pipe.db)
    assert tac_s["battle"]["format"] == "singles"
    assert tac_s["battle"]["bring_count"] == 3
    pipe.trigger_ai_advice_sync()
    assert "FORMAT LOCK = SINGLES" in captured_messages[-1][0]["content"]
    assert "單打對戰" in captured_messages[-1][1]["content"]

    pipe.team_store.upsert_team(d_team, activate=True)
    pipe.bind_active_team()
    tac_d = build_tactical_context(pipe.tracker.session, pipe.advisor.build_advice(pipe.tracker.session), d_team, pipe.db)
    assert tac_d["battle"]["format"] == "doubles"
    assert tac_d["battle"]["bring_count"] == 4
    pipe.trigger_ai_advice_sync()
    assert "FORMAT LOCK = DOUBLES" in captured_messages[-1][0]["content"]
    assert "雙打對戰" in captured_messages[-1][1]["content"]


def test_battle_end_detection_modes() -> None:
    # 1. Split-screen BATTLE_RESULT after match progressed
    tr1 = BattleTracker()
    tr1.ingest(FrameObservation(1.0, 1, SceneType.COMMAND_SELECT, player_active_name="烈咬陸鯊", opponent_active_name="班基拉斯"))
    evs1 = tr1.ingest(
        FrameObservation(5.0, 2, SceneType.BATTLE_RESULT, battle_ended_signal="result_split_screen")
    )
    assert tr1.session.ended_at is not None
    assert tr1.session.phase == "ended"
    assert tr1.just_ended is True
    assert any(e.event_type == EventType.BATTLE_END for e in evs1)

    # Subsequent idle frames must NOT mutate ended session or clear ended_at
    tr1.ingest(FrameObservation(6.0, 3, SceneType.BATTLE_ACTION, subtitle_text="假雜訊 測試文字"))
    assert tr1.session.ended_at is not None
    assert tr1.session.phase == "ended"

    # 2. Singles all-fainted (3 distinct opponent fainted; Mega + base form of Salamence must NOT count as 2)
    tr2 = BattleTracker()
    tr2.session.format = "singles"
    for ts, opp_raw in [(2.0, "西獅海壬"), (4.0, "超級暴飛龍"), (6.0, "暴飛龍"), (8.0, "班基拉斯")]:
        tr2.ingest(FrameObservation(ts, int(ts), SceneType.COMMAND_SELECT, player_active_name="烈咬陸鯊", opponent_active_name=opp_raw))
        tr2.ingest(FrameObservation(ts + 0.5, int(ts) + 10, SceneType.BATTLE_ACTION, subtitle_text=f"對手的{opp_raw}倒下了！"))
    assert tr2.session.ended_at is not None
    assert tr2.session.phase == "ended"

    # 3. Forfeit / end subtitle
    tr3 = BattleTracker()
    tr3.ingest(FrameObservation(1.0, 1, SceneType.COMMAND_SELECT, player_active_name="皮卡丘", opponent_active_name="快龍"))
    tr3.ingest(
        FrameObservation(
            4.0,
            2,
            SceneType.BATTLE_ACTION,
            subtitle_text="對戰獲勝！你戰勝了對手！",
            battle_ended_signal="end_subtitle",
        )
    )
    assert tr3.session.ended_at is not None
    assert tr3.session.phase == "ended"


class _DummyFrameSource(FrameSource):
    def __init__(self, images: list[np.ndarray]) -> None:
        self._images = images

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def frames(self) -> Iterator[CapturedFrame]:
        for idx, img in enumerate(self._images):
            yield CapturedFrame(image=img, timestamp_s=float(idx), frame_index=idx, source="dummy")


def test_pipeline_auto_archives_and_rolls_over_to_new_battle(tmp_path: Path) -> None:
    pipe = BattlePipeline(
        db_path=tmp_path / "rollover.db",
        meta_dir=tmp_path / "m",
        teams_path=tmp_path / "t.json",
        llm_config_path=tmp_path / "llm.yaml",
    )
    team = _make_team("t1", "測試單打", "singles", ["班基拉斯", "烈咬陸鯊", "熾焰咆哮虎"])
    pipe.team_store.upsert_team(team, activate=True)
    pipe.bind_active_team()
    first_id = pipe.tracker.session.session_id

    blank = np.zeros((180, 320, 3), dtype=np.uint8)
    calls = {"n": 0}

    def fake_parse(_img: np.ndarray, timestamp_s: float = 0.0, frame_index: int = 0) -> FrameObservation:
        calls["n"] += 1
        if frame_index == 0:
            return FrameObservation(timestamp_s, frame_index, SceneType.COMMAND_SELECT, player_active_name="班基拉斯", opponent_active_name="西獅海壬")
        if frame_index == 1:
            return FrameObservation(timestamp_s, frame_index, SceneType.BATTLE_RESULT, battle_ended_signal="result_split_screen")
        # frame 2 enters next match's TEAM_PREVIEW (pipeline will re-parse after rollover)
        return FrameObservation(
            timestamp_s,
            frame_index,
            SceneType.TEAM_PREVIEW,
            detected_format="singles",
            detected_format_confidence="strong",
            player_team_preview=[("班基拉斯", ""), ("烈咬陸鯊", ""), ("熾焰咆哮虎", "")],
        )

    pipe.parser.parse_frame = fake_parse  # type: ignore[method-assign]
    pipe._running = True
    pipe._mode = "replay:test"
    pipe._run_loop(_DummyFrameSource([blank, blank, blank]))

    # Match 1 should be persisted in SQLite with ended_at set
    saved_first = pipe.storage.get_session(first_id)
    assert saved_first is not None
    assert saved_first.ended_at is not None
    assert saved_first.phase == "ended"

    # Active current session must have rolled over to a brand new Match 2
    second_id = pipe.tracker.session.session_id
    assert second_id != first_id
    assert pipe.tracker.session.ended_at is None
    assert pipe.tracker.session.phase == "preview"
    assert pipe.tracker.session.turn == 1


def test_real_frames_intro_result_and_midbattle_no_false_end() -> None:
    if not SINGLES_FRAMES.exists() or not DOUBLES_FRAMES.exists():
        pytest.skip("Real recording frame fixtures not present in scratch directory")

    prof = load_roi_profile()
    cases = [
        (SINGLES_FRAMES / "f_024_seg_001_n01861_d47.jpg", SceneType.BATTLE_INTRO),
        (SINGLES_FRAMES / "f_172_seg_002_n03001_d14.jpg", SceneType.BATTLE_RESULT),
        (SINGLES_FRAMES / "f_034_seg_001_n02251_d45.jpg", SceneType.COMMAND_SELECT),
        (DOUBLES_FRAMES / "d_010_dbl_005_n01036.jpg", SceneType.BATTLE_INTRO),
        (DOUBLES_FRAMES / "d_209_dbl_007_n04006.jpg", SceneType.BATTLE_RESULT),
    ]
    for path, expected in cases:
        img = cv2.imread(str(path))
        assert img is not None, str(path)
        assert classify_scene(img, prof) == expected, f"Mismatch on {path.name}"

    # Verify 0 false BATTLE_RESULT across all frames before final result timestamps
    for p in sorted(SINGLES_FRAMES.glob("*.jpg")):
        sc = classify_scene(cv2.imread(str(p)), prof)
        if p.name != "f_172_seg_002_n03001_d14.jpg":
            assert sc != SceneType.BATTLE_RESULT, f"False BATTLE_RESULT on {p.name}"


def test_real_team_preview_header_detects_singles_and_doubles() -> None:
    if not SINGLES_FRAMES.exists() or not DOUBLES_FRAMES.exists():
        pytest.skip("Real recording frame fixtures not present in scratch directory")

    singles_paths = [
        SINGLES_FRAMES / "f_007_seg_001_n00631_d38.jpg",
        SINGLES_FRAMES / "f_008_seg_001_n00751_d13.jpg",
    ]
    doubles_paths = [
        DOUBLES_FRAMES / "d_001_dbl_005_n00001.jpg",
        DOUBLES_FRAMES / "d_002_dbl_005_n00226.jpg",
        DOUBLES_FRAMES / "d_004_dbl_005_n00631.jpg",
    ]

    for p in singles_paths:
        parser = FrameParser()
        obs = parser.parse_frame(cv2.imread(str(p)), timestamp_s=1.0, frame_index=1)
        assert obs.scene == SceneType.TEAM_PREVIEW
        assert obs.detected_format == "singles", p.name
        assert obs.detected_format_confidence == "strong"

    for p in doubles_paths:
        parser = FrameParser()
        obs = parser.parse_frame(cv2.imread(str(p)), timestamp_s=1.0, frame_index=1)
        assert obs.scene == SceneType.TEAM_PREVIEW
        assert obs.detected_format == "doubles", p.name
        assert obs.detected_format_confidence == "strong"

    # Even if user started with a Singles-tagged team, real Doubles Team Preview overrides format to "doubles"
    tr = BattleTracker()
    tr.apply_user_team(_make_team("s1", "誤選單打隊", "singles", ["雷吉艾斯", "雪妖女", "席多藍恩"]))
    assert tr.session.format == "singles"
    parser = FrameParser()
    obs = parser.parse_frame(cv2.imread(str(doubles_paths[1])), timestamp_s=2.0, frame_index=2)
    tr.ingest(obs)
    assert tr.session.format == "doubles"
