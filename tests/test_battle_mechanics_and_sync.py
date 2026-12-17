from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from poke_helper.assistant.advisor import BattleAdvisor
from poke_helper.assistant.battle_mechanics import precompute_member_scenarios, resolve_speed_modifiers
from poke_helper.assistant.damage_calc import calculate_damage
from poke_helper.assistant.meta_stats import MetaStatsStore
from poke_helper.assistant.pokedex_data import PokedexDB
from poke_helper.assistant.speed_calc import apply_speed_modifiers
from poke_helper.config import get_settings
from poke_helper.mcp_server import ToolContext, dispatch_mcp_tool
from poke_helper.state.battle_tracker import BattleTracker
from poke_helper.state.models import BattleSession, EventType, FieldState, PokemonBattleState
from poke_helper.state.storage import BattleStorage
from poke_helper.state.team_store import StatBlock, TeamStore, UserPokemonBuild, UserTeam
from poke_helper.ui.server import create_app
from poke_helper.vision.frame_parser import ActiveSlotObservation, FrameObservation, FrameParser
from poke_helper.vision.history_stitcher import HistoryLogEntry
from poke_helper.vision.scene_classifier import SceneType


def test_catalog_overrides_mega_z_and_golisopod() -> None:
    db = PokedexDB()
    garchomp_z = db.pokemon_by_key["445_2"]
    assert garchomp_z.zh_hant == "超級烈咬陸鯊Z"
    assert garchomp_z.types == ("龍",)
    assert garchomp_z.base_stats == {"hp": 108, "atk": 130, "def": 85, "spa": 141, "spd": 85, "spe": 151}

    golisopod_m = db.pokemon_by_key["768_1"]
    assert golisopod_m.zh_hant == "超級具甲武者"
    assert golisopod_m.types == ("蟲", "鋼")
    assert golisopod_m.base_stats == {"hp": 75, "atk": 150, "def": 175, "spa": 70, "spd": 120, "spe": 40}

    # Ensure 445_1 and 445_2 do not collide on zh_hant
    assert db.pokemon_by_name["超級烈咬陸鯊"].form_id == 1
    assert db.pokemon_by_name["超級烈咬陸鯊Z"].form_id == 2
    assert db.pokemon_by_name["超級阿勃梭魯Z"].form_id == 2
    assert db.pokemon_by_name["超級路卡利歐Z"].form_id == 2


def test_team_mega_z_and_item_precomputation() -> None:
    db = PokedexDB()

    garchomp = UserPokemonBuild(
        slot=1,
        species="烈咬陸鯊",
        item="烈咬陸鯊進化石Z",
        ability="粗糙皮膚",
        nature="內斂",
        moves=["大地之力", "流星群", "力量寶石", "大字爆炎"],
        stats=StatBlock(hp=200, atk=135, def_stat=115, spa=143, spd=105, spe=141),
        sp_spread=StatBlock(hp=17, atk=0, def_stat=0, spa=30, spd=0, spe=19),
    )
    comp_g = precompute_member_scenarios(garchomp, db, lang="zh-Hant")
    assert comp_g["effective_speed"] == 141
    assert comp_g["mega"] is not None
    assert comp_g["mega"]["name"] == "超級烈咬陸鯊Z"
    assert comp_g["mega"]["types"] == ["龍"]
    assert comp_g["mega"]["exact_stats"] == {"hp": 200, "atk": 135, "def": 105, "spa": 210, "spd": 105, "spe": 190}
    assert any(s["speed"] == 190 for s in comp_g["speed_scenarios"])

    sneasler = UserPokemonBuild(
        slot=2,
        species="大狃拉",
        item="白色香草",
        ability="輕裝",
        nature="固執",
        moves=["近身戰", "岩崩"],
        stats=StatBlock(hp=176, atk=187, def_stat=81, spa=54, spd=101, spe=163),
    )
    comp_s = precompute_member_scenarios(sneasler, db)
    assert any(s["speed"] == 326 and "輕裝" in s["label"] for s in comp_s["speed_scenarios"])

    zangoose = UserPokemonBuild(
        slot=3,
        species="貓鼬斬",
        item="劇毒寶珠",
        ability="中毒激升",
        nature="爽朗",
        moves=["硬撐", "近身戰"],
        stats=StatBlock(hp=167, atk=150, def_stat=80, spa=72, spd=80, spe=156),
    )
    comp_z = precompute_member_scenarios(zangoose, db)
    assert any("225" in h and "硬撐" in h for h in comp_z["tactical_highlights"])

    rillaboom = UserPokemonBuild(
        slot=4,
        species="轟擂金剛猩",
        item="奇跡種子",
        ability="青草製造者",
        nature="固執",
        moves=["青草滑梯"],
        stats=StatBlock(hp=199, atk=176, def_stat=111, spa=72, spd=102, spe=119),
    )
    comp_r = precompute_member_scenarios(rillaboom, db)
    assert any("1.56x" in h and "青草滑梯" in h for h in comp_r["tactical_highlights"])

    primarina = UserPokemonBuild(
        slot=5,
        species="西獅海壬",
        item="生命寶珠",
        ability="濕潤之聲",
        nature="內斂",
        moves=["巨聲", "月亮之力"],
        stats=StatBlock(hp=187, atk=84, def_stat=108, spa=176, spd=136, spe=86),
    )
    comp_p = precompute_member_scenarios(primarina, db)
    assert any("濕潤之聲" in h for h in comp_p["tactical_highlights"])


def test_full_mechanics_speed_damage_advisor_and_mcp(tmp_path) -> None:
    db = PokedexDB()

    # Speed modifiers: Unburden, Swift Swim, Quick Feet ignoring paralysis, Iron Ball
    mod_unb = resolve_speed_modifiers(item="白色香草", ability="輕裝", item_consumed=True)
    assert apply_speed_modifiers(163, ability_speed_mult=mod_unb["ability_mult"]) == 326

    mod_rain = resolve_speed_modifiers(ability="悠游自如", weather="下雨")
    assert mod_rain["ability_mult"] == 2.0

    mod_qf = resolve_speed_modifiers(ability="飛毛腿", status="麻痺")
    assert apply_speed_modifiers(
        100,
        paralyzed=mod_qf["paralyzed"],
        ability_speed_mult=mod_qf["ability_mult"],
        ignore_paralysis_drop=mod_qf["ignore_paralysis_drop"],
    ) == 150

    mod_ball = resolve_speed_modifiers(item="黑色鐵球")
    assert apply_speed_modifiers(100, item_speed_mult=mod_ball["item_mult"]) == 50

    # Damage modifiers: Immunities, Liquid Voice, Toxic Boost + Facade, Resist Berry, Focus Sash, Screens
    d_levitate = calculate_damage(
        move_name="地震",
        canonical_move_name="地震",
        move_type="地面",
        move_category="physical",
        move_power=100,
        attacker_types=("龍", "地面"),
        attacker_base_offense=130,
        defender_types=("惡", "龍"),
        defender_base_hp=92,
        defender_base_defense=90,
        defender_ability="飄浮",
    )
    assert d_levitate.max_dmg == 0 and "飄浮免疫" in d_levitate.ko_summary

    d_lv_plain = calculate_damage(
        move_name="巨声",
        canonical_move_name="巨聲",
        move_type="一般",
        move_category="special",
        move_power=90,
        attacker_types=("水", "妖精"),
        attacker_base_offense=126,
        defender_types=("岩石", "惡"),
        defender_base_hp=100,
        defender_base_defense=100,
    )
    d_lv_water = calculate_damage(
        move_name="巨声",
        canonical_move_name="巨聲",
        move_type="一般",
        move_category="special",
        move_power=90,
        attacker_types=("水", "妖精"),
        attacker_base_offense=126,
        defender_types=("岩石", "惡"),
        defender_base_hp=100,
        defender_base_defense=100,
        attacker_ability="濕潤之聲",
        attacker_item="生命寶珠",
    )
    assert d_lv_water.effectiveness == 2.0
    assert d_lv_water.min_dmg > d_lv_plain.max_dmg * 4

    d_facade = calculate_damage(
        move_name="硬撑",
        canonical_move_name="硬撐",
        move_type="一般",
        move_category="physical",
        move_power=70,
        attacker_types=("一般",),
        attacker_base_offense=115,
        defender_types=("一般",),
        defender_base_hp=100,
        defender_base_defense=90,
        attacker_ability="中毒激升",
        attacker_status="劇毒",
    )
    assert "硬撐翻倍(140)" in str(d_facade.applied_modifiers.get("mechanics"))
    assert "中毒激升 1.5x" in str(d_facade.applied_modifiers.get("mechanics"))

    d_berry_sash = calculate_damage(
        move_name="冰凍光束",
        canonical_move_name="冰凍光束",
        move_type="冰",
        move_category="special",
        move_power=90,
        attacker_types=("冰",),
        attacker_base_offense=141,
        defender_types=("龍", "地面"),
        defender_base_hp=108,
        defender_base_defense=85,
        defender_item="番荔果",
    )
    assert "番荔果 0.5x" in str(d_berry_sash.applied_modifiers.get("mechanics"))

    d_sash = calculate_damage(
        move_name="冰凍光束",
        canonical_move_name="冰凍光束",
        move_type="冰",
        move_category="special",
        move_power=90,
        attacker_types=("冰",),
        attacker_base_offense=141,
        defender_types=("龍", "地面"),
        defender_base_hp=108,
        defender_base_defense=85,
        defender_item="氣勢披帶",
        defender_current_hp_pct=100.0,
    )
    assert "氣勢披帶留1HP" in d_sash.ko_summary

    # Advisor & MCP Mega Z preview integration
    meta = MetaStatsStore(cache_dir=tmp_path / "m", db=db)
    team_store = TeamStore(path=tmp_path / "teams.json", db=db)
    team = UserTeam(
        team_id="t_megaz",
        name="MegaZ測試",
        format="singles",
        members=[
            UserPokemonBuild(
                slot=1,
                species="烈咬陸鯊",
                item="烈咬陸鯊進化石Z",
                ability="粗糙皮膚",
                nature="內斂",
                moves=["大地之力", "流星群"],
                stats=StatBlock(hp=200, atk=135, def_stat=115, spa=143, spd=105, spe=141),
                sp_spread=StatBlock(hp=17, atk=0, def_stat=0, spa=30, spd=0, spe=19),
            )
        ],
    )
    team_store.upsert_team(team, activate=True)
    storage = BattleStorage(db_path=tmp_path / "b.db")
    sess = BattleSession(
        session_id="s_megaz",
        format="singles",
        field=FieldState(weather="沙暴", opponent_light_screen=True),
        player_team={
            "烈咬陸鯊": PokemonBattleState(
                name="烈咬陸鯊",
                dex_id=445,
                side="player",
                is_active=True,
                hp_current=200,
                hp_max=200,
                item="烈咬陸鯊進化石Z",
                ability="粗糙皮膚",
                nature="內斂",
                sp_spread={"hp": 17, "atk": 0, "def": 0, "spa": 30, "spd": 0, "spe": 19},
                exact_stats={"hp": 200, "atk": 135, "def": 115, "spa": 143, "spd": 105, "spe": 141},
            )
        },
        opponent_team={
            "熾焰咆哮虎": PokemonBattleState(name="熾焰咆哮虎", dex_id=727, side="opponent", is_active=True, hp_pct=100.0)
        },
        player_active="烈咬陸鯊",
        player_actives=["烈咬陸鯊"],
        opponent_active="熾焰咆哮虎",
        opponent_actives=["熾焰咆哮虎"],
    )
    sess.player_team["烈咬陸鯊"].record_move("大地之力", pp_max=10, increment_used=False)
    storage.save(sess)

    adv = BattleAdvisor(db=db, meta=meta).build_advice(sess, lang="zh-Hant")
    assert any(r.get("is_mega_preview") and r.get("exact_speed") == 190 for r in adv["speed_board"])
    assert "190" in adv["speed_comparison"]["verdict"]
    assert adv["damage_estimates"][0]["mega_name"] == "超級烈咬陸鯊Z"
    assert adv["damage_estimates"][0]["applied_modifiers"]["screen_mult"] == 0.5

    ctx = ToolContext(db=db, meta=meta, team_store=team_store, storage=storage, api_url="http://127.0.0.1:59999")
    spd_z = dispatch_mcp_tool(
        "compare_speeds",
        {"player_pokemon": "超級烈咬陸鯊Z", "opponent_pokemon": "熾焰咆哮虎"},
        ctx=ctx,
    )
    assert spd_z["player"]["exact_speed"] == 190


def test_tracker_0pct_guard_switch_out_inplace_mega_and_sync(tmp_path) -> None:
    db = PokedexDB()
    ts = TeamStore(path=tmp_path / "teams.json", db=db)
    team = UserTeam(
        team_id="my_team",
        name="單打隊",
        format="singles",
        members=[
            UserPokemonBuild(
                slot=1,
                species="烈咬陸鯊",
                item="烈咬陸鯊進化石Z",
                ability="粗糙皮膚",
                nature="內斂",
                moves=["大地之力", "流星群"],
                stats=StatBlock(hp=200, atk=135, def_stat=115, spa=143, spd=105, spe=141),
                sp_spread=StatBlock(hp=17, atk=0, def_stat=0, spa=30, spd=0, spe=19),
            ),
            UserPokemonBuild(
                slot=2,
                species="大狃拉",
                item="白色香草",
                ability="輕裝",
                nature="固執",
                moves=["近身戰"],
                stats=StatBlock(hp=176, atk=187, def_stat=81, spa=54, spd=101, spe=163),
            ),
        ],
    )
    ts.upsert_team(team, activate=True)
    tracker = BattleTracker(db=db, team_store=ts)
    tracker.apply_user_team(team)

    # 1. Opponent enters via HUD -> auto logs SWITCH_IN in timeline
    tracker.ingest(
        FrameObservation(
            timestamp_s=1.0,
            frame_index=1,
            scene=SceneType.COMMAND_SELECT,
            player_active_name="烈咬陸鯊",
            opponent_active_name="熾焰咆哮虎",
            opponent_hp_pct=100.0,
            opponent_hp_is_exact=True,
        )
    )
    assert any(e.event_type == EventType.SWITCH_IN and e.actor == "熾焰咆哮虎" for e in tracker.session.events)

    # 2. Dark bar 0.0% pixel glitch (hp_is_exact=False) during switch MUST NOT mark 100% opp as 0% or fainted
    tracker.ingest(
        FrameObservation(
            timestamp_s=2.0,
            frame_index=2,
            scene=SceneType.COMMAND_SELECT,
            player_active_name="烈咬陸鯊",
            opponent_active_name="熾焰咆哮虎",
            opponent_hp_pct=0.0,
            opponent_hp_is_exact=False,
        )
    )
    assert tracker.session.opponent_team["熾焰咆哮虎"].hp_pct == 100.0
    assert tracker.session.opponent_team["熾焰咆哮虎"].is_fainted is False

    # 3. Voluntary switch-out preserves HP% and clears active/stages
    tracker.session.opponent_team["熾焰咆哮虎"].hp_pct = 65.0
    tracker.session.opponent_team["熾焰咆哮虎"].stat_stages["def"] = -1
    tracker.ingest(
        FrameObservation(
            timestamp_s=3.0,
            frame_index=3,
            scene=SceneType.BATTLE_ACTION,
            subtitle_text="對手收回了 熾焰咆哮虎！",
        )
    )
    assert tracker.session.opponent_team["熾焰咆哮虎"].is_active is False
    assert tracker.session.opponent_team["熾焰咆哮虎"].hp_pct == 65.0
    assert tracker.session.opponent_team["熾焰咆哮虎"].stat_stages == {}
    assert any(e.event_type == EventType.SWITCH_OUT and e.actor == "熾焰咆哮虎" for e in tracker.session.events)

    # 4. In-place Mega Evolution: Garchomp + Garchompite Z upgrades in-place to 超級烈咬陸鯊Z (Spe=190, SpA=210)
    tracker.ingest(
        FrameObservation(
            timestamp_s=4.0,
            frame_index=4,
            scene=SceneType.BATTLE_ACTION,
            subtitle_text="烈咬陸鯊超級進化成了 超級烈咬陸鯊！",
        )
    )
    assert "烈咬陸鯊" not in tracker.session.player_team
    assert "超級烈咬陸鯊Z" in tracker.session.player_team
    gz = tracker.session.player_team["超級烈咬陸鯊Z"]
    assert gz.is_mega is True
    assert gz.base_species == "烈咬陸鯊"
    assert gz.exact_stats["spe"] == 190
    assert gz.exact_stats["spa"] == 210
    assert len(gz.moves) == 2

    # Subsequent HUD showing base name "烈咬陸鯊" must map to existing Mega entry, NOT recreate "烈咬陸鯊"
    tracker.ingest(
        FrameObservation(
            timestamp_s=5.0,
            frame_index=5,
            scene=SceneType.COMMAND_SELECT,
            player_active_name="烈咬陸鯊",
            opponent_active_name="路卡利歐",
            opponent_hp_pct=100.0,
            opponent_hp_is_exact=True,
        )
    )
    assert "烈咬陸鯊" not in tracker.session.player_team
    assert tracker.session.player_active == "超級烈咬陸鯊Z"

    # 5. History Modal wrong-side pill for opponent 路卡利歐 is corrected to opponent
    tracker.ingest(
        FrameObservation(
            timestamp_s=6.0,
            frame_index=6,
            scene=SceneType.BATTLE_HISTORY_MODAL,
            history_turn=1,
            history_new_entries=[HistoryLogEntry(1, "player", "招式", "路卡利歐使出了 子彈拳！")],
        )
    )
    assert "路卡利歐" not in tracker.session.player_team
    assert any(m.name == "子彈拳" for m in tracker.session.opponent_team["路卡利歐"].moves)

    # 6. Low-confidence HUD ghost Pokémon ("大牙狸") is filtered out when user team is bound
    tracker.ingest(
        FrameObservation(
            timestamp_s=7.0,
            frame_index=7,
            scene=SceneType.COMMAND_SELECT,
            player_active_slots=[ActiveSlotObservation(0, "大牙狸", 176, 176, 100.0, True, True, name_confidence=0.60)],
            opponent_active_slots=[ActiveSlotObservation(0, "路卡利歐", hp_pct=100.0, hp_is_exact=True)],
        )
    )
    assert "大牙狸" not in tracker.session.player_team

    # 7. Stat changes, item consumption (White Herb + Unburden), ability & field/screen updates
    for t_idx, sub in enumerate(
        [
            "大狃拉使出了 近身戰！",
            "大狃拉的 防、特防降低了！",
            "大狃拉的 白色香草 恢復了能力！",
            "對手的路卡利歐發動了 威嚇！",
            "我方吹起了 順風！",
            "對手展開了 極光幕！",
        ],
        start=8,
    ):
        tracker.ingest(FrameObservation(timestamp_s=float(t_idx), frame_index=t_idx, scene=SceneType.BATTLE_ACTION, subtitle_text=sub))

    sn = tracker.session.player_team["大狃拉"]
    assert sn.item_consumed is True
    assert "unburden" in sn.volatile_effects
    assert sn.stat_stages.get("def", 0) == 0 and sn.stat_stages.get("spd", 0) == 0
    assert sn.stat_stages.get("atk", 0) == -1  # from opponent Intimidate while active
    assert tracker.session.opponent_team["路卡利歐"].ability == "威嚇"
    assert tracker.session.field.player_tailwind is True
    assert tracker.session.field.opponent_aurora_veil is True


def test_frame_parser_per_roi_diff_gating_and_default_fps(tmp_path) -> None:
    assert get_settings().capture_fps == 5.0

    parser = FrameParser()
    ocr_calls = {"n": 0}

    def fake_read_lines(_img, upscale_if_narrow=260, min_confidence=None):
        ocr_calls["n"] += 1
        return [], 1.0

    parser.ocr.read_lines = fake_read_lines  # type: ignore[method-assign]

    # Build synthetic 720x1600 COMMAND_SELECT frame (B > R + 25 on moves_panel, R > G + 15 on opponent_hud_card)
    frame = np.zeros((720, 1600, 3), dtype=np.uint8)
    # player_moves_panel: [0.76, 0.42, 0.96, 0.94] -> blue-indigo (BGR: 170, 50, 40)
    frame[int(0.42 * 720) : int(0.94 * 720), int(0.76 * 1600) : int(0.96 * 1600)] = (170, 50, 40)
    # opponent_hud_card: [0.785, 0.015, 0.960, 0.155] -> crimson-red (BGR: 60, 30, 180)
    frame[int(0.015 * 720) : int(0.155 * 720), int(0.785 * 1600) : int(0.960 * 1600)] = (60, 30, 180)

    obs1 = parser.parse_frame(frame, timestamp_s=0.0, frame_index=1)
    assert obs1.scene == SceneType.COMMAND_SELECT
    first_calls = ocr_calls["n"]
    assert first_calls >= 3  # opp + player + moves (+ fallback)

    # Identical frame 2 -> 0 OCR calls!
    ocr_calls["n"] = 0
    obs2 = parser.parse_frame(frame.copy(), timestamp_s=0.2, frame_index=2)
    assert obs2.ocr_triggered is False
    assert ocr_calls["n"] == 0

    # Frame 3 changes ONLY player_moves_panel -> triggers ONLY 1 OCR call (not opp/player cards)
    frame3 = frame.copy()
    frame3[int(0.45 * 720) : int(0.85 * 720), int(0.78 * 1600) : int(0.94 * 1600)] = (210, 60, 30)
    ocr_calls["n"] = 0
    obs3 = parser.parse_frame(frame3, timestamp_s=0.4, frame_index=3)
    assert obs3.ocr_triggered is True
    assert ocr_calls["n"] == 1

    # Verify /api/status & /api/teams return computed fields & 5 FPS default
    app = create_app(
        db_path=tmp_path / "db.sqlite",
        meta_dir=tmp_path / "meta",
        teams_path=tmp_path / "teams.json",
        llm_config_path=tmp_path / "llm.yaml",
    )
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert "default_capture_fps" in st
        paste = client.post(
            "/api/teams/import_paste",
            json={
                "text": "Garchomp @ Garchompite Z\nAbility: Rough Skin\nEVs: 140 HP / 244 SpA / 156 Spe\nModest Nature\n- Earth Power",
                "team_name": "Z測試",
                "format": "singles",
                "activate": True,
            },
        )
        assert paste.status_code == 200
        comp = paste.json()["team"]["members"][0]["computed"]
        assert comp["mega"]["name"] == "超級烈咬陸鯊Z"
