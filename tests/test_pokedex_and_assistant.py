"""Unit tests for Pokédex fuzzy OCR correction, Type Chart, Speed Tier, Damage Calc, and MetaStats."""

from __future__ import annotations

import json
from pathlib import Path

from poke_helper.assistant.damage_calc import calculate_damage, reverse_infer_offense
from poke_helper.assistant.meta_stats import MetaStatsStore
from poke_helper.assistant.pokedex_data import PokedexDB
from poke_helper.assistant.speed_calc import compare_speed_tiers
from poke_helper.assistant.type_chart import defensive_profile, type_effectiveness


def test_ocr_fuzzy_matching_real_glitches():
    db = PokedexDB()
    # Real OCR glitches observed during live Pokémon Champions recording
    cases = [
        ("西狮海王", "西獅海壬"),
        ("西海王", "西獅海壬"),
        ("烈咬隆藏", "烈咬陸鯊"),
        ("烈咬屋然", "烈咬陸鯊"),
        ("猫鼬靳", "貓鼬斬"),
        ("猫能听", "貓鼬斬"),
        ("骨纹巨驾", "骨紋巨聲鱷"),
        ("焰咆哮虎", "熾焰咆哮虎"),
        ("超级暴飛龍！", "超級暴飛龍"),
        ("暴飛龙", "暴飛龍"),
    ]
    for noisy, expected in cases:
        entry, score = db.match_pokemon(noisy)
        assert entry is not None, f"Failed to match {noisy}"
        assert entry.zh_hant == expected, f"{noisy} matched {entry.zh_hant} (score={score:.2f}), expected {expected}"

    move_cases = [
        ("力量石", "力量寶石"),
        ("硬撑", "硬撐"),
        ("擎掌奇装", "擊掌奇襲"),
        ("撃掌奇", "擊掌奇襲"),
        ("迎頭一撃", "迎頭一擊"),
        ("波導彈", "波導彈"),
        ("突襲", "突襲"),
        ("閃焰高歌", "閃焰高歌"),
        ("月亮之力！", "月亮之力"),
    ]
    for noisy, expected in move_cases:
        mv, _ = db.match_move(noisy)
        assert mv is not None and mv.zh_hant == expected


def test_type_chart():
    assert type_effectiveness("冰", ("龍", "地面")) == 4.0
    assert type_effectiveness("龍", ("水", "妖精")) == 0.0
    assert type_effectiveness("妖精", ("龍", "飛行")) == 2.0
    prof = defensive_profile(("龍", "地面"))
    assert "冰" in prof["4x"]
    assert "電" in prof["0x"]


def test_speed_tier_comparison():
    # Mega Salamence (120) vs Garchomp (102)
    cmp = compare_speed_tiers("烈咬陸鯊", 102, "超級暴飛龍", 120)
    assert cmp.player.max_positive == 169
    assert cmp.opponent.max_positive == 189
    assert "對手極速" in cmp.verdict

    # With player Tailwind (2x), Garchomp outspeeds Mega Salamence
    cmp_tw = compare_speed_tiers("烈咬陸鯊", 102, "超級暴飛龍", 120, player_tailwind=True)
    assert cmp_tw.player.uninvested > cmp_tw.opponent.max_positive


def test_damage_calc_and_reverse_inference():
    # Primarina (SpA 126) Moonblast (95, Fairy STAB) vs Zangoose (HP 167, SpD 60) with Crit
    res = calculate_damage(
        move_name="月亮之力",
        move_type="妖精",
        move_category="special",
        move_power=95,
        attacker_types=("水", "妖精"),
        attacker_base_offense=126,
        defender_types=("一般",),
        defender_base_hp=73,
        defender_base_defense=60,
        attacker_ev=252,
        attacker_nature=1.1,
        defender_hp_override=167,
        is_crit=True,
    )
    assert res.effectiveness == 1.0
    assert res.min_dmg > 120

    # Reverse-infer which presets can hit 160 damage on a crit
    inferred = reverse_infer_offense(
        observed_damage=160,
        move_name="月亮之力",
        move_type="妖精",
        move_category="special",
        move_power=95,
        attacker_types=("水", "妖精"),
        attacker_base_offense=126,
        defender_types=("一般",),
        defender_base_hp=73,
        defender_base_defense=60,
        defender_hp_override=167,
        is_crit=True,
    )
    assert len(inferred) >= 1


def test_meta_stats_store_filters_revealed_moves(tmp_path: Path):
    sample = {
        "li": {
            "730_0": {
                "waza": [["585", "95.2"], ["664", "88.0"], ["453", "62.1"]],
                "item": [["640", "45.0"], ["234", "20.0"]],
                "toku": [["204", "82.0"], ["67", "18.0"]],
                "seim": [["15", "70.0"]],
                "trai": [["20-00-00-20-02-00", "35.5"]],
            }
        }
    }
    (tmp_path / "9_rs_pdetail-3.json").write_text(json.dumps(sample), encoding="utf-8")
    store = MetaStatsStore(cache_dir=tmp_path)
    assert store.entry_count == 1
    meta = store.get_pokemon_meta(730, 0, revealed_moves=["月亮之力"])
    assert meta is not None
    assert meta["top_moves"][0]["revealed"] is True
    unrevealed_names = [m["name"] for m in meta["predicted_unrevealed_moves"]]
    assert "月亮之力" not in unrevealed_names
    assert "泡影的詠歎調" in unrevealed_names
    assert meta["top_spreads"][0]["label"] == "HP32 / 特攻32 / 特防2"
    assert meta["top_spreads"][0]["sp_values"] == {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}


def test_five_language_official_names_and_parsing():
    from poke_helper.state.battle_tracker import BattleTracker
    from poke_helper.vision.frame_parser import FrameObservation
    from poke_helper.vision.scene_classifier import SceneType

    db = PokedexDB()
    # Verify official 5-language names for Garchomp (#445) & Moonblast (#585)
    garchomp = db.pokemon_by_key["445_0"]
    assert garchomp.label("zh-Hant") == "烈咬陸鯊"
    assert garchomp.label("zh-Hans") == "烈咬陆鲨"
    assert garchomp.label("en") == "Garchomp"
    assert garchomp.label("ja") == "ガブリアス"
    assert garchomp.label("ko") == "한카리아스"

    # Fuzzy match works across all 5 languages (including Japanese, Korean, English)
    for query in ("Garchomp", "ガブリアス", "한카리아스", "烈咬陆鲨", "烈咬陸鯊"):
        p, _ = db.match_pokemon(query)
        assert p is not None and p.dex_id == 445

    # Verify newly added Mega Stone override (#2563 Meganiumite) in 5 languages
    mega_stone = db.item_by_id.get(2563)
    assert mega_stone is not None
    assert mega_stone.label("zh-Hant") == "大竺葵進化石"
    assert mega_stone.label("en") == "Meganiumite"
    assert mega_stone.label("ja") == "メガニウムナイト"
    assert mega_stone.label("ko") == "메가니움나이트"

    # Verify English & Japanese battle subtitle parsing
    tracker = BattleTracker(db=db)
    tracker.ingest(FrameObservation(1.0, 1, SceneType.BATTLE_ACTION, subtitle_text="The opposing Primarina used Moonblast!"))
    tracker.ingest(FrameObservation(2.0, 2, SceneType.BATTLE_ACTION, subtitle_text="相手のガブリアスの じしん！"))
    assert "西獅海壬" in tracker.session.opponent_team
    assert "烈咬陸鯊" in tracker.session.opponent_team

