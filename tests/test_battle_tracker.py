"""Unit tests for BattleTracker state machine, HistoryModalStitcher, and ground-truth reconciliation."""

from __future__ import annotations

from poke_helper.state.battle_tracker import BattleTracker
from poke_helper.state.models import EventSource, EventType
from poke_helper.vision.frame_parser import FrameObservation, MoveSlotObservation
from poke_helper.vision.history_stitcher import HistoryLogEntry, HistoryModalStitcher, ParsedHistoryPage
from poke_helper.vision.scene_classifier import SceneType


def test_history_stitcher_overlap_dedup():
    stitcher = HistoryModalStitcher()
    p1 = ParsedHistoryPage(
        turn=1,
        entries=[
            HistoryLogEntry(1, "player", "", "上吧！貓鼬斬！"),
            HistoryLogEntry(1, "opponent", "招式", "對手的西獅海壬使出了 月亮之力！"),
            HistoryLogEntry(1, "player", "HP減少", "貓鼬斬 HP 167→7"),
        ],
    )
    p2 = ParsedHistoryPage(
        turn=1,
        entries=[
            HistoryLogEntry(1, "opponent", "招式", "對手的西獅海壬使出了 月亮之力！"),
            HistoryLogEntry(1, "player", "HP減少", "貓鼬斬 HP 167→7"),
            HistoryLogEntry(1, "neutral", "", "擊中了要害！", is_highlight=True),
            HistoryLogEntry(1, "player", "持有物", "貓鼬斬使用了 劇毒寶珠！"),
        ],
    )
    a1 = stitcher.merge_page(p1)
    a2 = stitcher.merge_page(p2)
    assert len(a1) == 3
    assert len(a2) == 2
    assert len(stitcher.get_turn_entries(1)) == 5


def test_battle_tracker_live_and_history_reconciliation():
    tracker = BattleTracker()

    # 1. Command select HUD observation
    tracker.ingest(
        FrameObservation(
            timestamp_s=1.0,
            frame_index=1,
            scene=SceneType.COMMAND_SELECT,
            player_active_name="烈咬陸鯊",
            player_hp_current=200,
            player_hp_max=200,
            opponent_active_name="西獅海壬",
            opponent_hp_pct=100.0,
            player_moves=[
                MoveSlotObservation("大地之力", 12, 12),
                MoveSlotObservation("力量寶石", 20, 20),
            ],
        )
    )
    assert tracker.session.player_active == "烈咬陸鯊"
    assert tracker.session.opponent_active == "西獅海壬"

    # 2. Repeated noisy live subtitle (must be debounced to 1 event)
    for idx, ts in enumerate([2.0, 2.5, 3.0]):
        tracker.ingest(
            FrameObservation(
                timestamp_s=ts,
                frame_index=idx + 2,
                scene=SceneType.BATTLE_ACTION,
                subtitle_text="對手的西海王使出了 月亮之力！",
            )
        )
    move_events = [e for e in tracker.session.events if e.event_type == EventType.MOVE_USED]
    assert len(move_events) == 1
    assert move_events[0].actor == "西獅海壬"
    assert move_events[0].move == "月亮之力"
    assert tracker.session.opponent_team["西獅海壬"].moves[0].pp_used == 1

    # 3. History Modal ground-truth sync promotes live event and fills missed HP/item events
    tracker.ingest(
        FrameObservation(
            timestamp_s=10.0,
            frame_index=20,
            scene=SceneType.BATTLE_HISTORY_MODAL,
            history_turn=1,
            history_new_entries=[
                HistoryLogEntry(1, "opponent", "招式", "對手的西獅海壬使出了 月亮之力！"),
                HistoryLogEntry(1, "player", "HP減少", "猫鼬靳 HP167一7"),
                HistoryLogEntry(1, "player", "持有物", "貓鼬斬使用了 劇毒寶珠！"),
            ],
        )
    )
    assert move_events[0].source == EventSource.HISTORY_MODAL
    hp_events = [e for e in tracker.session.events if e.event_type == EventType.HP_CHANGE]
    assert any(e.hp_before == 167 and e.hp_after == 7 for e in hp_events)
    assert tracker.session.player_team["貓鼬斬"].item == "劇毒寶珠"

    # 4. Mega evolution upgrades active opponent to Mega Salamence
    tracker.ingest(
        FrameObservation(
            timestamp_s=20.0,
            frame_index=40,
            scene=SceneType.BATTLE_ACTION,
            subtitle_text="對手的暴飛龍超级進化成了 超級暴飛龍！",
        )
    )
    assert tracker.session.opponent_active == "超級暴飛龍"
    assert tracker.session.opponent_team["超級暴飛龍"].is_mega is True
