"""Unit tests for BattleTracker state machine, HistoryModalStitcher, and ground-truth reconciliation."""

from __future__ import annotations

from poke_helper.assistant.advisor import BattleAdvisor
from poke_helper.state.battle_tracker import BattleTracker
from poke_helper.state.models import EventSource, EventType
from poke_helper.vision.frame_parser import ActiveSlotObservation, FrameObservation, MoveSlotObservation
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


def test_doubles_2v2_tracking_and_advisor():
    tracker = BattleTracker()
    tracker.ingest(
        FrameObservation(
            timestamp_s=1.0,
            frame_index=1,
            scene=SceneType.COMMAND_SELECT,
            detected_format="doubles",
            field_banner_text="青草場地狀態 5/5",
            player_active_slots=[
                ActiveSlotObservation(0, "轟擂金剛猩", 199, 199, 100.0, True, is_selecting_command=True),
                ActiveSlotObservation(1, "雪妖女", 151, 151, 100.0, True, is_selecting_command=False),
            ],
            opponent_active_slots=[
                ActiveSlotObservation(0, "幽尾玄魚", hp_pct=100.0, hp_is_exact=True),
                ActiveSlotObservation(1, "紅蓮鎧騎", hp_pct=100.0, hp_is_exact=True),
            ],
            player_moves=[
                MoveSlotObservation("木槌", 16, 16),
                MoveSlotObservation("青草滑梯", 20, 20),
                MoveSlotObservation("擊掌奇襲", 12, 12),
            ],
        )
    )
    assert tracker.session.format == "doubles"
    assert tracker.session.field.terrain == "青草場地"
    assert tracker.session.field.terrain_turns == "5/5"
    assert tracker.session.player_actives == ["轟擂金剛猩", "雪妖女"]
    assert tracker.session.opponent_actives == ["幽尾玄魚", "紅蓮鎧騎"]

    # History modal percentage HP delta ("幽尾玄魚 HP 100% → 0%")
    tracker.ingest(
        FrameObservation(
            timestamp_s=12.0,
            frame_index=24,
            scene=SceneType.BATTLE_HISTORY_MODAL,
            history_turn=1,
            history_new_entries=[
                HistoryLogEntry(1, "opponent", "HP減少", "幽尾玄魚 HP 100% → 0%"),
                HistoryLogEntry(1, "opponent", "招式", "對手的紅蓮鎧騎使出了 鎧農炮！"),
            ],
        )
    )
    assert tracker.session.opponent_team["幽尾玄魚"].is_fainted is True
    assert tracker.session.opponent_team["紅蓮鎧騎"].moves[0].name == "鎧農炮"

    advisor = BattleAdvisor()
    adv = advisor.build_advice(tracker.session)
    assert adv["format"] == "doubles"
    assert len(adv["speed_board"]) == 4
    assert len(adv["opponent_weaknesses_list"]) == 2


def test_doubles_left_right_cancel_and_speed_order_proof():
    tracker = BattleTracker()
    advisor = BattleAdvisor()

    # Step 1: Select Left (Rillaboom), move to Right (Froslass), then CANCEL back to Left!
    for idx, (sel_left, moves) in enumerate(
        [
            (True, [MoveSlotObservation("木槌", 16, 16)]),
            (False, [MoveSlotObservation("冰凍光束", 10, 10)]),
            (True, [MoveSlotObservation("木槌", 16, 16)]),  # cancelled back to Left!
        ]
    ):
        tracker.ingest(
            FrameObservation(
                timestamp_s=float(idx + 1),
                frame_index=idx + 1,
                scene=SceneType.COMMAND_SELECT,
                detected_format="doubles",
                player_active_slots=[
                    ActiveSlotObservation(0, "轟擂金剛猩", 199, 199, 100.0, True, is_selecting_command=sel_left),
                    ActiveSlotObservation(1, "雪妖女", 151, 151, 100.0, True, is_selecting_command=not sel_left),
                ],
                opponent_active_slots=[
                    ActiveSlotObservation(0, "幽尾玄魚", hp_pct=100.0, hp_is_exact=True),
                    ActiveSlotObservation(1, "紅蓮鎧騎", hp_pct=100.0, hp_is_exact=True),
                ],
                player_moves=moves,
            )
        )
        # Simulate brief target-selection / cancel transition frame with no move execution
        tracker.ingest(FrameObservation(timestamp_s=float(idx + 1.5), frame_index=idx + 10, scene=SceneType.BATTLE_ACTION))

    # Turn MUST still be 1, zero fake moves logged, and selecting_pokemon switched cleanly back to Left
    assert tracker.session.turn == 1
    assert tracker.session.selecting_pokemon == "轟擂金剛猩"
    assert [e for e in tracker.session.events if e.event_type == EventType.MOVE_USED] == []
    adv_left = advisor.build_advice(tracker.session)
    assert all(d["move_name"] == "木槌" for d in adv_left["damage_estimates"])

    # Step 2: Actual 4-Pokémon speed-order execution:
    # #1 Rillaboom Fake Out (priority -> excluded from speed proof)
    # #2 Opponent Basculegion Wave Crash (normal priority -> faster!)
    # #3 Player Froslass Ice Beam (normal priority -> slower than Basculegion => Scarf/Swift Swim proof!)
    # #4 Opponent Basculegion faints -> immediately removed from opponent_actives
    for ts, sub in [
        (10.0, "轟擂金剛猩使出了 擊掌奇襲！"),
        (12.0, "對手的幽尾玄魚使出了 波動衝！"),
        (14.0, "雪妖女使出了 冰凍光束！"),
        (16.0, "對手的幽尾玄魚倒下了！"),
    ]:
        tracker.ingest(FrameObservation(timestamp_s=ts, frame_index=int(ts), scene=SceneType.BATTLE_ACTION, subtitle_text=sub))

    moves = [e for e in tracker.session.events if e.event_type == EventType.MOVE_USED]
    assert [m.action_order for m in moves] == [1, 2, 3]
    assert "幽尾玄魚" not in tracker.session.opponent_actives
    assert len(tracker.session.speed_proofs) == 1
    assert tracker.session.speed_proofs[0].faster_pokemon == "幽尾玄魚"
    assert tracker.session.speed_proofs[0].slower_pokemon == "雪妖女"

    # Returning to COMMAND_SELECT after real execution now advances turn to 2
    tracker.ingest(FrameObservation(timestamp_s=20.0, frame_index=20, scene=SceneType.COMMAND_SELECT))
    assert tracker.session.turn == 2


