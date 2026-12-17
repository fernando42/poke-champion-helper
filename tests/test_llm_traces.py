from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from poke_helper.assistant.llm_advisor import OpenAIMcpCoach
from poke_helper.assistant.meta_stats import MetaStatsStore
from poke_helper.assistant.pokedex_data import get_pokedex_db
from poke_helper.mcp_server import ToolContext
from poke_helper.state.models import BattleSession, EventType, FieldState, OperationEvent, PokemonBattleState
from poke_helper.state.storage import BattleStorage, export_llm_trace_markdown
from poke_helper.state.team_store import StatBlock, TeamStore, UserPokemonBuild, UserTeam
from poke_helper.ui.server import create_app


def _build_ctx(tmp_path: Path, session_id: str = "sess_trace_01") -> ToolContext:
    db = get_pokedex_db()
    meta = MetaStatsStore(cache_dir=tmp_path / "meta", db=db)
    team_store = TeamStore(path=tmp_path / "teams.json", db=db)
    team = UserTeam(
        team_id="team_trace_1",
        name="Trace測試隊",
        format="doubles",
        members=[
            UserPokemonBuild(
                slot=1,
                species="烈咬陸鯊",
                item="生命寶珠",
                ability="粗糙皮膚",
                nature="內斂",
                moves=["大地之力", "流沙深淵", "龍星群", "守住"],
                stats=StatBlock(hp=200, atk=135, def_stat=115, spa=143, spd=105, spe=141),
            )
        ],
    )
    team_store.upsert_team(team, activate=True)
    storage = BattleStorage(db_path=tmp_path / "battles.db")
    sess = BattleSession(
        session_id=session_id,
        format="doubles",
        turn=3,
        phase="command",
        selecting_pokemon="烈咬陸鯊",
        field=FieldState(weather="Sandstorm", weather_turns="3"),
        player_team={
            "烈咬陸鯊": PokemonBattleState(
                name="烈咬陸鯊",
                side="player",
                is_active=True,
                hp_current=180,
                hp_max=200,
                hp_pct=90.0,
                item="生命寶珠",
                ability="粗糙皮膚",
                nature="內斂",
                exact_stats={"hp": 200, "atk": 135, "def": 115, "spa": 143, "spd": 105, "spe": 141},
            )
        },
        opponent_team={
            "熾焰咆哮虎": PokemonBattleState(
                name="熾焰咆哮虎",
                side="opponent",
                is_active=True,
                hp_pct=75.0,
                ability="威嚇",
            )
        },
        player_active="烈咬陸鯊",
        player_actives=["烈咬陸鯊"],
        opponent_active="熾焰咆哮虎",
        opponent_actives=["熾焰咆哮虎"],
        events=[
            OperationEvent(
                turn=2,
                timestamp_s=12.5,
                side="opponent",
                event_type=EventType.ABILITY_REVEALED,
                actor="熾焰咆哮虎",
                ability="威嚇",
                detail="熾焰咆哮虎發動了威嚇！",
            )
        ],
    )
    storage.save(sess)
    return ToolContext(db=db, meta=meta, team_store=team_store, storage=storage, api_url="http://127.0.0.1:59999")


def test_llm_trace_multi_round_snapshot_and_frame_persistence(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "usage": {"prompt_tokens": 300, "completion_tokens": 45, "total_tokens": 345},
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "第一輪先查一次對位傷害與速度。",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_dmg_1",
                                        "type": "function",
                                        "function": {
                                            "name": "calculate_damage_tool",
                                            "arguments": json.dumps(
                                                {
                                                    "attacker": "烈咬陸鯊",
                                                    "defender": "熾焰咆哮虎",
                                                    "move": "大地之力",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "usage": {
                    "prompt_tokens": 520,
                    "completion_tokens": 80,
                    "total_tokens": 600,
                    "completion_tokens_details": {"reasoning_tokens": 55},
                },
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "<think>大地之力高機率收掉 75% HP 咆哮虎。</think>\n建議烈咬陸鯊直接使出大地之力擊殺熾焰咆哮虎。",
                        },
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    coach = OpenAIMcpCoach(config_path=tmp_path / "llm.yaml", http_client=client)
    coach.save_config(
        {
            "enabled": True,
            "base_url": "http://mock-llm.local/v1",
            "api_key": "sk-never-leak-secret-key",
            "model": "qwen-test-32b",
            "context_length": 1024,
            "log_thoughts_path": str(tmp_path / "coach.log"),
        }
    )
    fake_jpeg = b"\xff\xd8\xff\xe0FAKE_JPEG_DATA\xff\xd9"
    advice = coach.advise(
        ctx,
        lang="zh-Hant",
        turn=3,
        phase="command",
        battle_format="doubles",
        trigger_source="auto",
        scene="command_select",
        frame_jpeg=fake_jpeg,
    )
    assert advice.error is None
    assert advice.trace_id is not None
    assert "大地之力" in advice.text

    stored = ctx.storage.get_llm_trace(advice.trace_id)
    assert stored is not None
    assert stored["status"] == "ok"
    assert stored["session_id"] == "sess_trace_01"
    assert stored["trigger_source"] == "auto"
    assert stored["scene"] == "command_select"
    assert stored["has_frame"] is True
    assert ctx.storage.get_llm_trace_frame(advice.trace_id) == fake_jpeg

    # Ensure API key never leaks into persisted trace
    dumped = json.dumps(stored, ensure_ascii=False)
    assert "sk-never-leak-secret-key" not in dumped

    # Input prompts & battlefield snapshot
    assert "BATTLE OBJECTIVE" in stored["request"]["system_prompt"]
    assert "烈咬陸鯊" in stored["request"]["user_prompt"]
    assert stored["battle_snapshot"]["field"]["weather"] == "Sandstorm"
    assert stored["battle_snapshot"]["my_active"][0]["name"] == "烈咬陸鯊"
    assert stored["battle_snapshot"]["opponent_active"][0]["name"] == "熾焰咆哮虎"
    assert len(stored["battle_snapshot"]["recent_events"]) == 1

    # Multi-round thoughts, tool calls, token usage, and final vs raw output
    assert len(stored["rounds"]) == 2
    assert "第一輪先查一次對位傷害與速度" in stored["rounds"][0]["assistant_thought"]
    tc0 = stored["rounds"][0]["tool_calls"][0]
    assert tc0["tool"] == "calculate_damage_tool"
    assert tc0["args"]["move"] == "大地之力"
    assert tc0["result"]["max_dmg"] > 0
    assert tc0["sent_chars"] <= len(tc0["sent_content"]) + 10
    assert stored["usage_total"]["prompt_tokens"] == 820
    assert stored["usage_total"]["completion_tokens"] == 125
    assert stored["usage_total"]["total_tokens"] == 945
    assert stored["usage_total"]["reasoning_tokens"] == 55
    assert "<think>" in stored["raw_final_content"]
    assert stored["final_advice"] == "建議烈咬陸鯊直接使出大地之力擊殺熾焰咆哮虎。"
    assert len(stored["messages"]) == 5
    assert stored["messages"][-1]["role"] == "assistant"

    md = export_llm_trace_markdown(stored)
    assert "场上实际情况" in md
    assert "Round 1" in md and "calculate_damage_tool" in md
    assert "sk-never-leak-secret-key" not in md


def test_llm_trace_400_fallback_and_500_error_capture(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path, session_id="sess_fb_err")

    # 1. 400 fallback trace
    def fb_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "tools" in body:
            return httpx.Response(400, json={"error": {"message": "tools unsupported"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "守住試探。"}}]},
        )

    coach = OpenAIMcpCoach(config_path=tmp_path / "fb.yaml", http_client=httpx.Client(transport=httpx.MockTransport(fb_handler)))
    coach.save_config(
        {"enabled": True, "base_url": "http://mock-llm.local/v1", "model": "gguf-local", "log_thoughts_path": ""}
    )
    res_fb = coach.advise(ctx, lang="zh-Hant", turn=1, phase="command")
    assert res_fb.error is None and res_fb.trace_id is not None
    tr_fb = ctx.storage.get_llm_trace(res_fb.trace_id)
    assert tr_fb is not None
    assert tr_fb["request"]["fallback_toolless"] is True
    assert tr_fb["rounds"][0]["fallback_triggered"] is True
    assert tr_fb["rounds"][0]["http_status"] == 400
    assert tr_fb["rounds"][0]["tool_calls"][0]["mode"] == "fallback_embed"

    # 2. HTTP 500 error trace
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "upstream model crashed"}})

    coach_err = OpenAIMcpCoach(
        config_path=tmp_path / "err.yaml",
        http_client=httpx.Client(transport=httpx.MockTransport(err_handler)),
    )
    coach_err.save_config(
        {"enabled": True, "base_url": "http://mock-llm.local/v1", "model": "broken-model", "log_thoughts_path": ""}
    )
    res_err = coach_err.advise(ctx, lang="zh-Hant", turn=2, phase="command")
    assert res_err.error is not None and res_err.trace_id is not None
    tr_err = ctx.storage.get_llm_trace(res_err.trace_id)
    assert tr_err is not None
    assert tr_err["status"] == "error"
    assert "upstream model crashed" in (tr_err["error"] or "")
    assert tr_err["rounds"][0]["http_status"] == 500

    # Filter & clear queries
    ok_only = ctx.storage.list_llm_traces(status="ok")
    assert ok_only["total"] == 1
    err_only = ctx.storage.list_llm_traces(status="error")
    assert err_only["total"] == 1
    search_res = ctx.storage.list_llm_traces(query="broken-model")
    assert search_res["total"] == 1 and search_res["traces"][0]["trace_id"] == res_err.trace_id

    assert ctx.storage.delete_llm_trace(res_fb.trace_id) is True
    assert ctx.storage.get_llm_trace(res_fb.trace_id) is None
    assert ctx.storage.clear_llm_traces(session_id="sess_fb_err") == 1
    assert ctx.storage.list_llm_traces()["total"] == 0


def test_fastapi_llm_trace_endpoints_and_ui_tab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKE_HELPER_LANG", "zh-Hant")
    app = create_app(
        db_path=tmp_path / "api_traces.db",
        meta_dir=tmp_path / "meta",
        teams_path=tmp_path / "teams.json",
        llm_config_path=tmp_path / "llm.yaml",
    )
    storage: BattleStorage = app.state.pipeline.storage
    storage.save_llm_trace(
        {
            "trace_id": "llm_20261217_000001_abc123",
            "created_at": "2026-12-17T00:00:01+00:00",
            "session_id": "sess_api_01",
            "format": "singles",
            "turn": 4,
            "phase": "command",
            "scene": "command_select",
            "trigger_source": "manual",
            "lang": "zh-Hant",
            "model": "qwen-debug",
            "status": "ok",
            "elapsed_ms": 420.5,
            "request": {"user_prompt": "測試輸入", "system_prompt": "SYS"},
            "battle_snapshot": {
                "session_id": "sess_api_01",
                "format": "singles",
                "turn": 4,
                "phase": "command",
                "scene": "command_select",
                "field": {},
                "my_active": [{"name": "烈咬陸鯊"}],
                "opponent_active": [{"name": "西獅海壬", "hp_pct": 60.0}],
            },
            "rounds": [{"round": 1, "http_status": 200, "elapsed_ms": 410.0, "assistant_thought": "思考中", "tool_calls": []}],
            "tool_calls_used": [],
            "usage_total": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            "thoughts": "思考中",
            "raw_final_content": "<think>思考中</think>換人聯防。",
            "final_advice": "換人聯防。",
        },
        frame_jpeg=b"\xff\xd8\xff\xe0TEST\xff\xd9",
    )

    with TestClient(app) as client:
        html = client.get("/").text
        assert "tab-llm-logs" in html
        assert "AI 交互日誌" in html

        listed = client.get("/api/llm/traces").json()
        assert listed["total"] == 1
        assert listed["traces"][0]["has_frame"] is True
        assert listed["traces"][0]["has_thoughts"] is True

        detail = client.get("/api/llm/traces/llm_20261217_000001_abc123").json()
        assert detail["frame_url"] == "/api/llm/traces/llm_20261217_000001_abc123/frame"
        assert detail["final_advice"] == "換人聯防。"

        frame_resp = client.get("/api/llm/traces/llm_20261217_000001_abc123/frame")
        assert frame_resp.status_code == 200
        assert frame_resp.headers["content-type"].startswith("image/jpeg")

        md_resp = client.get("/api/llm/traces/llm_20261217_000001_abc123/markdown")
        assert md_resp.status_code == 200
        assert "西獅海壬" in md_resp.text and "思考中" in md_resp.text

        del_resp = client.delete("/api/llm/traces/llm_20261217_000001_abc123")
        assert del_resp.status_code == 200
        assert client.get("/api/llm/traces/llm_20261217_000001_abc123").status_code == 404

        clr_resp = client.delete("/api/llm/traces")
        assert clr_resp.status_code == 200
        assert clr_resp.json()["deleted_count"] == 0
