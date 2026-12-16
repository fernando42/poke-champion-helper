from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from poke_helper.assistant.advisor import BattleAdvisor
from poke_helper.assistant.damage_calc import calculate_damage
from poke_helper.assistant.pokedex_data import get_pokedex_db
from poke_helper.state.battle_tracker import BattleTracker
from poke_helper.state.models import BattleSession, PokemonBattleState
from poke_helper.state.team_store import (
    StatBlock,
    TeamStore,
    UserPokemonBuild,
    UserTeam,
    parse_showdown_paste,
    recompute_stats_from_sp,
)
from poke_helper.vision.ocr_engine import OcrEngine
from poke_helper.vision.team_ocr import parse_team_image

REAL_FRAME_DIR = Path(
    r"C:\Users\zyr\.gemini\antigravity\brain\0fc978bf-f2b3-49f0-95c0-d978617884fa\scratch\team_ui_frames"
)


def test_champions_lv50_sp_formula_matches_real_screenshots() -> None:
    db = get_pokedex_db()

    tyranitar = UserPokemonBuild(
        slot=1,
        species="班基拉斯",
        nature="固執",
        sp_spread=StatBlock(hp=32, atk=32, def_stat=2, spa=0, spd=0, spe=0),
    )
    recompute_stats_from_sp(tyranitar, db)
    assert tyranitar.stats.to_plain_dict() == {
        "hp": 207,
        "atk": 204,
        "def": 132,
        "spa": 103,
        "spd": 120,
        "spe": 81,
    }

    garchomp = UserPokemonBuild(
        slot=2,
        species="烈咬陸鯊",
        nature="內斂",
        sp_spread=StatBlock(hp=17, atk=0, def_stat=0, spa=30, spd=0, spe=19),
    )
    recompute_stats_from_sp(garchomp, db)
    assert garchomp.stats.to_plain_dict() == {
        "hp": 200,
        "atk": 135,
        "def": 115,
        "spa": 143,
        "spd": 105,
        "spe": 141,
    }


def test_team_store_crud_persistence_and_matching(tmp_path: Path) -> None:
    db = get_pokedex_db()
    store_path = tmp_path / "teams.json"
    store = TeamStore(path=store_path, db=db)

    t1 = UserTeam(
        team_id="sand_dubs",
        name="砂暴雙打",
        format="doubles",
        members=[
            UserPokemonBuild(slot=1, species="Tyranitar", item="突擊背心", ability="揚沙", nature="固執", moves=["岩崩", "拍落"]),
            UserPokemonBuild(slot=2, species="Garchomp", item="氣勢披帶", ability="粗糙皮膚", moves=["地震", "守住"]),
            UserPokemonBuild(slot=3, species="Gengar", moves=["暗影球", "污泥炸彈"]),
            UserPokemonBuild(slot=4, species="Incineroar", ability="威嚇", moves=["擊掌奇襲", "拋下狠話"]),
        ],
    )
    t2 = UserTeam(
        team_id="singles_alt",
        name="單打測試",
        format="singles",
        members=[
            UserPokemonBuild(slot=1, species="ピカチュウ", moves=["十萬伏特"]),
            UserPokemonBuild(slot=2, species="卡比獸", moves=["泰山壓頂"]),
            UserPokemonBuild(slot=3, species="快龍", moves=["神速"]),
        ],
    )

    store.upsert_team(t1, activate=True)
    store.upsert_team(t2, activate=False)
    assert store.active_team_id == "sand_dubs"

    # Reload from disk and verify canonical zh_hant names
    reloaded = TeamStore(path=store_path, db=db)
    assert len(reloaded.list_teams()) == 2
    got = reloaded.get_active_team()
    assert got is not None
    assert got.members[0].species == "班基拉斯"
    assert got.members[1].species == "烈咬陸鯊"

    matched = reloaded.find_matching_team(["班基拉斯", "烈咬陸鯊", "耿鬼"], battle_format="doubles")
    assert matched is not None
    assert matched.team_id == "sand_dubs"

    reloaded.set_active_team("singles_alt")
    assert reloaded.active_team_id == "singles_alt"
    assert reloaded.delete_team("singles_alt") is True
    assert reloaded.active_team_id == "sand_dubs"


def test_parse_showdown_paste() -> None:
    db = get_pokedex_db()
    paste = """
    Tyranitar @ Assault Vest
    Ability: Sand Stream
    EVs: 252 HP / 252 Atk / 4 SpD
    Adamant Nature
    - Rock Slide
    - Knock Off
    - Low Kick
    - Tera Blast

    Garchomp @ Focus Sash
    Ability: Rough Skin
    EVs: 4 HP / 252 SpA / 252 Spe
    Timid Nature
    - Draco Meteor
    - Earth Power
    - Flamethrower
    - Protect
    """
    team = parse_showdown_paste(paste, db=db, team_name="SD導入", battle_format="doubles")
    assert team.name == "SD導入"
    assert len(team.members) == 2
    t_mon = team.members[0]
    assert t_mon.species == "班基拉斯"
    assert t_mon.item == "突擊背心"
    assert t_mon.ability == "揚沙"
    assert t_mon.nature == "固執"
    assert t_mon.sp_spread.to_plain_dict() == {"hp": 32, "atk": 32, "spd": 1}
    assert t_mon.stats.hp == 207
    assert t_mon.stats.atk == 204


def test_advisor_uses_exact_user_stats_and_doubles_spread_factor(tmp_path: Path) -> None:
    db = get_pokedex_db()
    team = UserTeam(
        team_id="exact_test",
        name="精確隊",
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
    tracker = BattleTracker(db=db, team_store=TeamStore(path=tmp_path / "t.json", db=db))
    tracker.apply_user_team(team)
    tracker.session.format = "doubles"
    tracker.session.player_team["烈咬陸鯊"].is_active = True
    tracker.session.player_active = "烈咬陸鯊"
    tracker.session.player_actives = ["烈咬陸鯊"]
    tracker.session.opponent_team["班基拉斯"] = PokemonBattleState(
        name="班基拉斯",
        side="opponent",
        is_active=True,
        hp_pct=100.0,
    )
    tracker.session.opponent_active = "班基拉斯"
    tracker.session.opponent_actives = ["班基拉斯"]

    advice = BattleAdvisor(db=db).build_advice(tracker.session)
    assert advice["speed_board"]
    p_row = next(r for r in advice["speed_board"] if r["side"] == "player")
    assert p_row["exact_speed"] == 141
    assert any("確速" in d or "我方" in d for d in [advice["speed_comparison"]["verdict"]])

    # Compare single-target vs Doubles 0.75x spread move calculation
    single_res = calculate_damage(
        move_name="岩崩",
        move_type="Rock",
        move_category="physical",
        move_power=75,
        attacker_types=["Rock", "Dark"],
        attacker_base_offense=134,
        defender_types=["Fire", "Dark"],
        defender_base_hp=95,
        defender_base_defense=90,
        attacker_stat_override=204,
        is_doubles_spread=False,
    )
    spread_res = calculate_damage(
        move_name="岩崩",
        move_type="Rock",
        move_category="physical",
        move_power=75,
        attacker_types=["Rock", "Dark"],
        attacker_base_offense=134,
        defender_types=["Fire", "Dark"],
        defender_base_hp=95,
        defender_base_defense=90,
        attacker_stat_override=204,
        is_doubles_spread=True,
    )
    assert spread_res.max_dmg < single_res.max_dmg
    assert abs(spread_res.max_dmg - int(single_res.max_dmg * 0.75)) <= 1


def test_real_two_page_team_ocr_merge() -> None:
    p1 = REAL_FRAME_DIR / "t_14_n1281_d28.jpg"
    p2 = REAL_FRAME_DIR / "mid_n1410_d4.jpg"
    if not p1.exists() or not p2.exists():
        pytest.skip("Real team screenshot fixtures not present in scratch directory")

    img1 = cv2.imread(str(p1))
    img2 = cv2.imread(str(p2))
    assert img1 is not None and img2 is not None

    db = get_pokedex_db()
    ocr = OcrEngine()
    page1_type, team = parse_team_image(img1, ocr=ocr, db=db, team_name="實機雙打隊", battle_format="doubles")
    assert page1_type == "abilities_moves"
    assert len(team.members) == 6

    page2_type, merged = parse_team_image(img2, ocr=ocr, base_team=team, db=db)
    assert page2_type == "stats"
    assert len(merged.members) == 6

    by_species = {m.species: m for m in merged.members}
    for sp in ("班基拉斯", "熾焰咆哮虎", "烈咬陸鯊", "骨紋巨聲鱷", "三首惡龍", "貓鼬斬"):
        assert sp in by_species

    tyr = by_species["班基拉斯"]
    assert tyr.ability == "揚沙"
    assert tyr.stats.hp == 207
    assert tyr.stats.atk == 204
    assert tyr.stats.spe == 81
    assert tyr.nature == "固執"

    gar = by_species["烈咬陸鯊"]
    assert gar.stats.hp == 200
    assert gar.stats.spa == 143
    assert gar.stats.spe == 141
    assert gar.nature == "內斂"
