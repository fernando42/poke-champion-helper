"""Unified Pokémon Champions battle mechanics engine: Mega Stones, items, abilities, statuses, stages & field effects."""

from __future__ import annotations

import re
from typing import Any

from poke_helper.assistant.pokedex_data import PokedexDB, PokemonEntry, normalize_ocr_text
from poke_helper.assistant.speed_calc import apply_speed_modifiers, calc_champions_hp, calc_champions_stat
from poke_helper.assistant.type_chart import type_effectiveness

STAT_KEYS: tuple[str, ...] = ("hp", "atk", "def", "spa", "spd", "spe")

# Canonical zh_hant type-boosting items (1.2x)
TYPE_BOOST_ITEMS: dict[str, str] = {
    "木炭": "火",
    "神秘水滴": "水",
    "奇跡種子": "草",
    "磁鐵": "電",
    "不融冰": "冰",
    "黑帶": "格鬥",
    "毒針": "毒",
    "柔軟沙子": "地面",
    "銳利鳥嘴": "飛行",
    "彎曲的湯匙": "超能力",
    "銀粉": "蟲",
    "硬石頭": "岩石",
    "詛咒之符": "幽靈",
    "龍之牙": "龍",
    "黑色眼鏡": "惡",
    "金屬膜": "鋼",
    "妖精之羽": "妖精",
    "絲綢圍巾": "一般",
}

# Canonical zh_hant super-effective halving berries (0.5x when effective > 1.0)
RESIST_BERRIES: dict[str, str] = {
    "巧可果": "火",
    "千香果": "水",
    "燭木果": "電",
    "羅子果": "草",
    "番荔果": "冰",
    "蓮蒲果": "格鬥",
    "通通果": "毒",
    "腰木果": "地面",
    "稜瓜果": "飛行",
    "福祿果": "超能力",
    "扁櫻果": "蟲",
    "草蠶果": "岩石",
    "佛柑果": "幽靈",
    "莓榴果": "龍",
    "刺耳果": "惡",
    "霹霹果": "鋼",
    "燈漿果": "一般",
    "洛玫果": "妖精",
}

SPEED_HALVING_ITEMS: set[str] = {
    "黑色鐵球",
    "強制鍛鍊器",
    "力量護腕",
    "力量腰帶",
    "力量鏡",
    "力量束帶",
    "力量護踝",
    "力量負重",
}

CONSUMABLE_ITEMS: set[str] = {
    "白色香草",
    "文柚果",
    "氣勢披帶",
    "逃脫按鍵",
    "驅勁能量",
    "紅牌",
    "屬性空",  # no-op safety
    *RESIST_BERRIES.keys(),
}

SOUND_MOVES: set[str] = {
    "巨聲",
    "爆音波",
    "蟲鳴",
    "閃焰高歌",
    "魅惑之聲",
    "魅誘之聲",
    "大聲咆哮",
    "鱗片噪音",
    "吵鬧",
    "輪唱",
    "回聲",
    "泡影的詠歎調",
    "破音",
    "精神噪音",
    "古老之歌",
    "喋喋不休",
}

PUNCH_MOVES: set[str] = {
    "冰凍拳",
    "火焰拳",
    "雷電拳",
    "吸取拳",
    "音速拳",
    "子彈拳",
    "爆裂拳",
    "真氣拳",
    "彗星拳",
    "暗影拳",
    "衝天拳",
    "臂錘",
    "冰錘",
    "水流連打",
    "暗冥強擊",
    "憤怒之拳",
    "噴射拳",
}

WEATHER_SPEED_ABILITIES: dict[str, tuple[str, str]] = {
    "悠游自如": ("rain", "雨天 2x"),
    "葉綠素": ("sun", "晴天 2x"),
    "撥沙": ("sand", "沙暴 2x"),
    "撥雪": ("snow", "下雪 2x"),
}

TERRAIN_SPEED_ABILITIES: dict[str, tuple[str, str]] = {
    "衝浪之尾": ("electric", "電氣場地 2x"),
}

_FULLWIDTH_XYZ = str.maketrans({"Ｘ": "X", "Ｙ": "Y", "Ｚ": "Z", "ｘ": "x", "ｙ": "y", "ｚ": "z"})


def normalize_weather(weather: str | None) -> str:
    w = (weather or "").strip().lower()
    if any(k in w for k in ("晴", "sun", "にほんばれ", "쾌청")):
        return "sun"
    if any(k in w for k in ("雨", "rain", "あめ", "비")):
        return "rain"
    if any(k in w for k in ("沙", "sand", "すな", "모래")):
        return "sand"
    if any(k in w for k in ("雪", "snow", "hail", "ゆき", "눈")):
        return "snow"
    return ""


def normalize_terrain(terrain: str | None) -> str:
    t = (terrain or "").strip().lower()
    if any(k in t for k in ("電", "电", "electric", "エレキ", "일렉")):
        return "electric"
    if any(k in t for k in ("草", "grass", "グラス", "그래스")):
        return "grassy"
    if any(k in t for k in ("精神", "psychic", "サイコ", "사이코")):
        return "psychic"
    if any(k in t for k in ("霧", "雾", "mist", "ミスト", "미스트")):
        return "misty"
    return ""


def normalize_status(status: str | None) -> str:
    s = (status or "").strip().lower()
    if not s:
        return ""
    if any(k in s for k in ("灼", "burn", "やけど", "화상")):
        return "burn"
    if any(k in s for k in ("麻", "para", "まひ", "마비")):
        return "paralysis"
    if any(k in s for k in ("劇毒", "剧毒", "badly", "toxic", "もうどく", "맹독")):
        return "toxic"
    if any(k in s for k in ("毒", "poison", "どく", "독")):
        return "poison"
    if any(k in s for k in ("睡", "sleep", "ねむり", "잠듬")):
        return "sleep"
    if any(k in s for k in ("冰", "凍", "freeze", "こおり", "얼음")):
        return "freeze"
    return s


def is_mega_stone(item_name: str | None) -> bool:
    """Return True if item_name is a Mega Evolution stone (excluding Eviolite)."""
    if not item_name:
        return False
    norm = normalize_ocr_text(item_name).translate(_FULLWIDTH_XYZ).strip()
    low = norm.lower()
    if "奇石" in norm or "eviolite" in low:
        return False
    return (
        "進化石" in norm
        or "进化石" in norm
        or bool(re.search(r"ite(?:\s*[xyz])?$", low))
        or "ナイト" in norm
        or "나이트" in norm
    )


def _extract_mega_stone_stem_and_variant(item_zh: str, item_en: str = "") -> tuple[str, str]:
    """Extract base species stem and optional X/Y/Z suffix from a Mega Stone name."""
    norm_zh = item_zh.translate(_FULLWIDTH_XYZ).strip()
    m_zh = re.match(r"^(.+?)(?:進化石|进化石)\s*([XYZ])?$", norm_zh, flags=re.IGNORECASE)
    if m_zh:
        return m_zh.group(1).strip(), (m_zh.group(2) or "").upper()
    norm_en = item_en.translate(_FULLWIDTH_XYZ).strip()
    m_en = re.match(r"^(.+?)ite(?:\s*([XYZ]))?$", norm_en, flags=re.IGNORECASE)
    if m_en:
        return m_en.group(1).strip(), (m_en.group(2) or "").upper()
    return "", ""


def resolve_mega_entry(
    base_entry: PokemonEntry | None,
    item_name: str | None,
    db: PokedexDB,
) -> PokemonEntry | None:
    """Resolve the target Mega / Mega-Z PokemonEntry for a Pokémon holding a Mega Stone."""
    if base_entry is None or not is_mega_stone(item_name):
        return None
    assert item_name is not None

    it_ent, _ = db.match_item(item_name, min_score=0.55)
    item_zh = it_ent.zh_hant if it_ent else normalize_ocr_text(item_name)
    item_en = it_ent.en if it_ent else item_name
    stem, variant = _extract_mega_stone_stem_and_variant(item_zh, item_en)

    # Confirm stone corresponds to base_entry's dex_id (avoid e.g. Tyranitar holding Garchompite)
    if stem:
        matched_species, score = db.match_pokemon(stem, min_score=0.45)
        if matched_species is not None and matched_species.dex_id != base_entry.dex_id:
            # Allow English stem truncation like "Charizard" from "Charizardite" if score is weak
            if score >= 0.70:
                return None

    mega_forms = [
        p
        for p in db.pokemon
        if p.dex_id == base_entry.dex_id
        and p.form_id > 0
        and ("超級" in p.zh_hant or "mega" in p.en.lower())
    ]
    if not mega_forms:
        return None

    if variant in ("X", "Y", "Z"):
        for mf in mega_forms:
            zh_norm = mf.zh_hant.translate(_FULLWIDTH_XYZ).upper()
            en_norm = mf.en.translate(_FULLWIDTH_XYZ).upper()
            if zh_norm.endswith(variant) or re.search(rf"\b{variant}$", en_norm):
                return mf
        return None

    for mf in mega_forms:
        zh_norm = mf.zh_hant.translate(_FULLWIDTH_XYZ).upper()
        en_norm = mf.en.translate(_FULLWIDTH_XYZ).upper()
        if not (zh_norm.endswith(("X", "Y", "Z")) or re.search(r"\b[XYZ]$", en_norm)):
            return mf
    return mega_forms[0]


def compute_stats_for_entry(
    entry: PokemonEntry,
    sp_spread: dict[str, int] | None,
    nature_name: str | None,
    db: PokedexDB,
    fallback_base_entry: PokemonEntry | None = None,
    fallback_base_stats: dict[str, int] | None = None,
) -> dict[str, int]:
    """Compute exact Lv50 Champions stats for `entry` from SP spread (or back-solved from base stats)."""
    sp_map = dict(sp_spread or {})
    nat_ent = None
    if nature_name:
        nat_ent, _ = db.match_nature(nature_name, min_score=0.55)

    out: dict[str, int] = {}
    for k in STAT_KEYS:
        sp_val = sp_map.get(k)
        nat_mult = 1.0
        if nat_ent and k != "hp":
            if nat_ent.plus == k:
                nat_mult = 1.1
            elif nat_ent.minus == k:
                nat_mult = 0.9

        if sp_val is None and fallback_base_entry is not None and fallback_base_stats and k in fallback_base_stats:
            fb_val = int(fallback_base_stats[k])
            fb_base = int(fallback_base_entry.base_stats[k])
            if k == "hp":
                sp_val = max(0, min(32, fb_val - fb_base - 75))
            else:
                # Reverse floor((base + 20 + sp) * nat_mult) ~= fb_val
                approx = int(round(fb_val / nat_mult)) - fb_base - 20
                sp_val = max(0, min(32, approx))
                # Fine-tune 1 SP step if rounding hit boundary
                for cand in (sp_val, max(0, sp_val - 1), min(32, sp_val + 1)):
                    if calc_champions_stat(fb_base, cand, nat_mult) == fb_val:
                        sp_val = cand
                        break

        if sp_val is None:
            continue
        if k == "hp":
            out["hp"] = calc_champions_hp(entry.base_stats["hp"], sp_val)
        else:
            out[k] = calc_champions_stat(entry.base_stats[k], sp_val, nat_mult)
    return out


def resolve_mega_evolution(
    base_entry: PokemonEntry | None,
    item_name: str | None,
    sp_spread: dict[str, int] | None,
    nature_name: str | None,
    db: PokedexDB,
    fallback_base_stats: dict[str, int] | None = None,
    lang: str = "zh-Hant",
) -> dict[str, Any] | None:
    """Resolve Mega form metadata + exact Lv50 stats for a Pokémon holding a Mega Stone."""
    mega_ent = resolve_mega_entry(base_entry, item_name, db)
    if mega_ent is None or base_entry is None:
        return None
    exact = compute_stats_for_entry(
        mega_ent,
        sp_spread=sp_spread,
        nature_name=nature_name,
        db=db,
        fallback_base_entry=base_entry,
        fallback_base_stats=fallback_base_stats,
    )
    return {
        "entry": mega_ent,
        "name": mega_ent.zh_hant,
        "label": mega_ent.label(lang),
        "dex_id": mega_ent.dex_id,
        "form_id": mega_ent.form_id,
        "types": list(mega_ent.types),
        "base_stats": dict(mega_ent.base_stats),
        "exact_stats": exact,
    }


def resolve_speed_modifiers(
    *,
    item: str | None = None,
    ability: str | None = None,
    status: str | None = None,
    weather: str | None = None,
    terrain: str | None = None,
    stage: int = 0,
    tailwind: bool = False,
    item_consumed: bool = False,
    volatile_effects: list[str] | tuple[str, ...] = (),
    weather_negated: bool = False,
) -> dict[str, Any]:
    """Compute item/ability/status speed multipliers and human-readable modifier badges."""
    item_mult = 1.0
    ability_mult = 1.0
    ignore_paralysis_drop = False
    labels: list[str] = []

    st_norm = normalize_status(status)
    w_norm = "" if weather_negated else normalize_weather(weather)
    t_norm = normalize_terrain(terrain)
    volatiles = set(volatile_effects or ())

    if stage != 0:
        labels.append(f"速{stage:+d}")

    if item and not item_consumed:
        if item == "講究圍巾":
            item_mult *= 1.5
            labels.append("圍巾 1.5x")
        elif item in SPEED_HALVING_ITEMS:
            item_mult *= 0.5
            labels.append(f"{item} 0.5x")
        elif item == "驅勁能量" and "booster_spe" in volatiles:
            item_mult *= 1.5
            labels.append("驅勁速度 1.5x")

    if ability:
        if ability in WEATHER_SPEED_ABILITIES:
            req_w, w_lbl = WEATHER_SPEED_ABILITIES[ability]
            if w_norm == req_w:
                ability_mult *= 2.0
                labels.append(f"{ability}({w_lbl})")
        elif ability in TERRAIN_SPEED_ABILITIES:
            req_t, t_lbl = TERRAIN_SPEED_ABILITIES[ability]
            if t_norm == req_t:
                ability_mult *= 2.0
                labels.append(f"{ability}({t_lbl})")
        elif ability == "輕裝" and (item_consumed or "unburden" in volatiles):
            ability_mult *= 2.0
            labels.append("輕裝 2x")
        elif ability == "飛毛腿" and st_norm in ("burn", "paralysis", "poison", "toxic", "sleep", "freeze"):
            ability_mult *= 1.5
            ignore_paralysis_drop = True
            labels.append("飛毛腿 1.5x")

    if tailwind:
        labels.append("順風 2x")
    if st_norm == "paralysis" and not ignore_paralysis_drop:
        labels.append("麻痺 0.5x")

    return {
        "item_mult": item_mult,
        "ability_mult": ability_mult,
        "ignore_paralysis_drop": ignore_paralysis_drop,
        "paralyzed": st_norm == "paralysis",
        "labels": labels,
    }


def resolve_damage_modifiers(
    *,
    move_name: str,
    canonical_move_name: str | None = None,
    move_type: str,
    move_category: str,
    move_power: int,
    attacker_types: tuple[str, ...] | list[str],
    defender_types: tuple[str, ...] | list[str],
    attacker_item: str | None = None,
    defender_item: str | None = None,
    attacker_ability: str | None = None,
    defender_ability: str | None = None,
    attacker_status: str | None = None,
    defender_status: str | None = None,
    attacker_item_consumed: bool = False,
    defender_item_consumed: bool = False,
    attacker_volatiles: list[str] | tuple[str, ...] = (),
    defender_volatiles: list[str] | tuple[str, ...] = (),
    weather: str | None = None,
    terrain: str | None = None,
    defender_hp_pct: float | None = None,
    is_crit: bool = False,
) -> dict[str, Any]:
    """Resolve full item, ability, status, and move-special multipliers for damage calculation."""
    mv_key = canonical_move_name or normalize_ocr_text(move_name)
    mv_low = (move_name or "").strip().lower()
    eff_type = move_type
    eff_power = int(move_power)
    atk_vol = set(attacker_volatiles or ())
    atk_st = normalize_status(attacker_status)
    w_norm = normalize_weather(weather)
    notes: list[str] = []

    weather_negated = (attacker_ability in ("無關天氣", "氣閘")) or (defender_ability in ("無關天氣", "氣閘"))
    if weather_negated and w_norm:
        notes.append("無關天氣(無視天氣)")

    # 1. Move type & power conversions
    ability_power_mult = 1.0
    if (mv_key == "氣象球" or mv_low == "weather ball") and not weather_negated and w_norm in ("sun", "rain", "sand", "snow"):
        eff_power = 100
        eff_type = {"sun": "火", "rain": "水", "sand": "岩石", "snow": "冰"}[w_norm]
        notes.append(f"氣象球→{eff_type}100")

    if attacker_ability == "濕潤之聲" and mv_key in SOUND_MOVES:
        eff_type = "水"
        notes.append("濕潤之聲→水")
    elif attacker_ability in ("妖精皮膚", "冰凍皮膚", "飛行皮膚", "電氣皮膚") and eff_type == "一般":
        eff_type = {
            "妖精皮膚": "妖精",
            "冰凍皮膚": "冰",
            "飛行皮膚": "飛行",
            "電氣皮膚": "電",
        }[attacker_ability]
        ability_power_mult *= 1.2
        notes.append(f"{attacker_ability} 1.2x")
    elif attacker_ability == "一般皮膚" and eff_type != "一般":
        eff_type = "一般"
        ability_power_mult *= 1.2
        notes.append("一般皮膚 1.2x")

    ignore_burn = False
    if (mv_key == "硬撐" or mv_low == "facade") and atk_st in ("burn", "poison", "toxic", "paralysis"):
        eff_power = eff_power * 2
        ignore_burn = True
        notes.append("硬撐翻倍(140)")
    elif (mv_key == "拍落" or mv_low == "knock off") and defender_item and not defender_item_consumed and not is_mega_stone(defender_item):
        ability_power_mult *= 1.5
        notes.append("拍落有道具 1.5x")

    # 2. Defensive immunities (abilities & Air Balloon)
    immune_reason: str | None = None
    if eff_type == "地面":
        if defender_ability == "飄浮":
            immune_reason = "飄浮免疫"
        elif defender_item == "氣球" and not defender_item_consumed:
            immune_reason = "氣球免疫"
    elif eff_type == "火" and defender_ability == "引火":
        immune_reason = "引火免疫"
    elif eff_type == "水" and defender_ability in ("儲水", "引水", "乾燥皮膚"):
        immune_reason = f"{defender_ability}免疫"
    elif eff_type == "電" and defender_ability in ("避雷針", "蓄電", "電氣引擎"):
        immune_reason = f"{defender_ability}免疫"
    elif eff_type == "草" and defender_ability == "食草":
        immune_reason = "食草免疫"

    eff = 0.0 if immune_reason else type_effectiveness(eff_type, defender_types)

    # 3. STAB
    stab_mult = 1.0
    if eff_type in attacker_types:
        if attacker_ability == "適應力":
            stab_mult = 2.0
            notes.append("適應力 2.0x")
        else:
            stab_mult = 1.5

    # 4. Attacker offensive stat / ability multipliers
    atk_stat_mult = 1.0
    if attacker_ability in ("大力士", "瑜伽之力") and move_category == "physical":
        atk_stat_mult *= 2.0
        notes.append(f"{attacker_ability} 2x")
    elif attacker_ability == "中毒激升" and move_category == "physical" and atk_st in ("poison", "toxic"):
        atk_stat_mult *= 1.5
        notes.append("中毒激升 1.5x")
    elif attacker_ability == "毅力" and move_category == "physical" and atk_st in (
        "burn", "poison", "toxic", "paralysis", "sleep", "freeze"
    ):
        atk_stat_mult *= 1.5
        ignore_burn = True
        notes.append("毅力 1.5x")
    elif attacker_ability == "引火" and eff_type == "火" and "flash_fire" in atk_vol:
        atk_stat_mult *= 1.5
        notes.append("引火激活 1.5x")
    elif attacker_ability == "太陽之力" and move_category == "special" and not weather_negated and w_norm == "sun":
        atk_stat_mult *= 1.5
        notes.append("太陽之力 1.5x")

    if attacker_ability == "技術高手" and eff_power <= 60:
        ability_power_mult *= 1.5
        notes.append("技術高手 1.5x")
    elif attacker_ability == "猛火" and eff_type == "火" and "low_hp_boost" in atk_vol:
        atk_stat_mult *= 1.5
    elif attacker_ability == "激流" and eff_type == "水" and "low_hp_boost" in atk_vol:
        atk_stat_mult *= 1.5
    elif attacker_ability == "茂盛" and eff_type == "草" and "low_hp_boost" in atk_vol:
        atk_stat_mult *= 1.5

    # 5. Defender stat & damage-reduction multipliers
    def_stat_mult = 1.0
    if defender_item == "突擊背心" and not defender_item_consumed and move_category == "special":
        def_stat_mult *= 1.5
        notes.append("突擊背心 1.5x")
    elif defender_item == "進化奇石" and not defender_item_consumed:
        def_stat_mult *= 1.5
        notes.append("進化奇石 1.5x")

    if defender_ability == "毛皮大衣" and move_category == "physical":
        def_stat_mult *= 2.0
        notes.append("毛皮大衣 2x")

    def_damage_mult = 1.0
    if defender_ability == "冰鱗粉" and move_category == "special":
        def_damage_mult *= 0.5
        notes.append("冰鱗粉 0.5x")
    elif defender_ability == "厚脂肪" and eff_type in ("火", "冰"):
        def_damage_mult *= 0.5
        notes.append("厚脂肪 0.5x")
    elif defender_ability == "乾燥皮膚" and eff_type == "火":
        def_damage_mult *= 1.25
        notes.append("乾燥皮膚弱火 1.25x")
    elif defender_ability in ("多重鱗片", "幻影防守") and (defender_hp_pct is None or defender_hp_pct >= 99.5):
        def_damage_mult *= 0.5
        notes.append(f"{defender_ability} 0.5x")
    elif defender_ability in ("過濾", "堅硬岩石", "稜鏡裝甲") and eff > 1.0:
        def_damage_mult *= 0.75
        notes.append(f"{defender_ability} 0.75x")

    # 6. Attacker item multiplier & defender resist berry
    item_mult = 1.0
    if attacker_item and not attacker_item_consumed:
        if attacker_item == "生命寶珠":
            item_mult = 1.3
            notes.append("命玉 1.3x")
        elif attacker_item == "講究頭帶" and move_category == "physical":
            item_mult = 1.5
            notes.append("頭帶 1.5x")
        elif attacker_item == "講究眼鏡" and move_category == "special":
            item_mult = 1.5
            notes.append("眼鏡 1.5x")
        elif TYPE_BOOST_ITEMS.get(attacker_item) == eff_type:
            item_mult = 1.2
            notes.append(f"{attacker_item} 1.2x")
        elif attacker_item == "達人帶" and eff > 1.0:
            item_mult = 1.2
            notes.append("達人帶 1.2x")
        elif attacker_item == "力量頭帶" and move_category == "physical":
            item_mult = 1.1
            notes.append("力量頭帶 1.1x")
        elif attacker_item == "博識眼鏡" and move_category == "special":
            item_mult = 1.1
            notes.append("博識眼鏡 1.1x")
        elif attacker_item == "拳擊手套" and mv_key in PUNCH_MOVES:
            item_mult = 1.1
            notes.append("拳擊手套 1.1x")

    resist_berry_mult = 1.0
    if defender_item and not defender_item_consumed and RESIST_BERRIES.get(defender_item) == eff_type and eff > 1.0:
        resist_berry_mult = 0.5
        notes.append(f"{defender_item} 0.5x")

    # 7. Full-HP survival note (Focus Sash / Sturdy)
    survival_note: str | None = None
    is_full_hp = defender_hp_pct is None or defender_hp_pct >= 99.5
    if is_full_hp and eff > 0.0:
        if defender_item == "氣勢披帶" and not defender_item_consumed:
            survival_note = "氣勢披帶留1HP"
        elif defender_ability == "結實":
            survival_note = "結實留1HP"

    return {
        "effective_move_type": eff_type,
        "effective_move_power": eff_power,
        "effectiveness": eff,
        "immune_reason": immune_reason,
        "stab_mult": stab_mult,
        "atk_stat_mult": atk_stat_mult,
        "ability_power_mult": ability_power_mult,
        "def_stat_mult": def_stat_mult,
        "def_damage_mult": def_damage_mult,
        "item_mult": item_mult,
        "resist_berry_mult": resist_berry_mult,
        "ignore_burn": ignore_burn,
        "weather_negated": weather_negated,
        "survival_note": survival_note,
        "notes": notes,
    }


def precompute_member_scenarios(member: Any, db: PokedexDB, lang: str = "zh-Hant") -> dict[str, Any]:
    """Pre-compute Mega/Mega-Z exact stats, conditional speed scenarios & item/ability highlights for a UserPokemonBuild."""
    entry = db.pokemon_by_name.get(member.species)
    if entry is None:
        entry, _ = db.match_pokemon(member.species, min_score=0.52)

    base_stats = member.stats.to_plain_dict() if hasattr(member.stats, "to_plain_dict") else dict(member.stats or {})
    sp_map = member.sp_spread.to_plain_dict() if hasattr(member.sp_spread, "to_plain_dict") else dict(member.sp_spread or {})
    if not base_stats and entry is not None and sp_map:
        base_stats = compute_stats_for_entry(entry, sp_map, member.nature, db)

    mega_info = resolve_mega_evolution(
        base_entry=entry,
        item_name=member.item,
        sp_spread=sp_map,
        nature_name=member.nature,
        db=db,
        fallback_base_stats=base_stats,
        lang=lang,
    )

    base_spe = base_stats.get("spe")
    spd_mod = resolve_speed_modifiers(item=member.item, ability=member.ability)
    eff_spe = (
        apply_speed_modifiers(
            base_spe,
            item_speed_mult=spd_mod["item_mult"],
            ability_speed_mult=spd_mod["ability_mult"],
        )
        if base_spe is not None
        else None
    )

    scenarios: list[dict[str, Any]] = []
    if base_spe is not None:
        if member.item == "講究圍巾":
            scenarios.append({"label": "無圍巾基礎", "speed": base_spe})
            scenarios.append({"label": "講究圍巾 (1.5x)", "speed": apply_speed_modifiers(base_spe, item_speed_mult=1.5)})
            scenarios.append({"label": "圍巾+順風", "speed": apply_speed_modifiers(base_spe, tailwind=True, item_speed_mult=1.5)})
        else:
            scenarios.append({"label": "常態實速", "speed": eff_spe})
            scenarios.append({"label": "順風 (2x)", "speed": apply_speed_modifiers(eff_spe, tailwind=True)})
            scenarios.append({"label": "+1 速", "speed": apply_speed_modifiers(eff_spe, stage=1)})
            scenarios.append({"label": "-1 速", "speed": apply_speed_modifiers(eff_spe, stage=-1)})
            scenarios.append({"label": "麻痺 (0.5x)", "speed": apply_speed_modifiers(eff_spe, paralyzed=True)})

        if member.ability == "輕裝" and member.item:
            scenarios.append({"label": "輕裝觸發 (2x)", "speed": apply_speed_modifiers(base_spe, ability_speed_mult=2.0)})
        if member.ability in WEATHER_SPEED_ABILITIES:
            _, w_lbl = WEATHER_SPEED_ABILITIES[member.ability]
            scenarios.append({"label": f"{member.ability}({w_lbl})", "speed": apply_speed_modifiers(base_spe, ability_speed_mult=2.0)})
        if member.ability in TERRAIN_SPEED_ABILITIES:
            _, t_lbl = TERRAIN_SPEED_ABILITIES[member.ability]
            scenarios.append({"label": f"{member.ability}({t_lbl})", "speed": apply_speed_modifiers(base_spe, ability_speed_mult=2.0)})

    mega_payload: dict[str, Any] | None = None
    if mega_info is not None:
        m_stats = mega_info["exact_stats"]
        m_spe = m_stats.get("spe")
        if m_spe is not None:
            scenarios.insert(1 if scenarios else 0, {"label": f"⚡ {mega_info['label']}", "speed": m_spe})
            scenarios.append({"label": f"⚡ Mega+順風", "speed": apply_speed_modifiers(m_spe, tailwind=True)})
        mega_payload = {
            "name": mega_info["name"],
            "label": mega_info["label"],
            "dex_id": mega_info["dex_id"],
            "form_id": mega_info["form_id"],
            "types": [db.type_label(t, lang) for t in mega_info["types"]],
            "base_stats": mega_info["base_stats"],
            "exact_stats": m_stats,
        }

    highlights: list[str] = []
    if mega_payload:
        ms = mega_payload["exact_stats"]
        stat_str = " / ".join(
            f"{lbl}{ms[k]}" for k, lbl in (("hp", "HP"), ("atk", "攻"), ("def", "防"), ("spa", "特攻"), ("spd", "特防"), ("spe", "速"))
            if k in ms
        )
        highlights.append(f"⚡ Mega後 {mega_payload['label']} ({'/'.join(mega_payload['types'])}): {stat_str}")

    if member.item == "突擊背心" and "spd" in base_stats:
        highlights.append(f"突擊背心: 有效特防 {int(base_stats['spd'] * 1.5)} (1.5x)")
    elif member.item == "進化奇石" and "def" in base_stats and "spd" in base_stats:
        highlights.append(f"進化奇石: 有效物防 {int(base_stats['def'] * 1.5)} / 特防 {int(base_stats['spd'] * 1.5)} (1.5x)")
    elif member.item == "生命寶珠":
        highlights.append("生命寶珠: 全攻擊招式 1.3x（扣 10% HP）")
    elif member.item == "講究頭帶" and "atk" in base_stats:
        highlights.append(f"講究頭帶: 物攻威力 1.5x（等效攻擊 {int(base_stats['atk'] * 1.5)}）")
    elif member.item == "講究眼鏡" and "spa" in base_stats:
        highlights.append(f"講究眼鏡: 特攻威力 1.5x（等效特攻 {int(base_stats['spa'] * 1.5)}）")
    elif member.item == "講究圍巾" and base_spe is not None:
        highlights.append(f"講究圍巾: 有效速度 {apply_speed_modifiers(base_spe, item_speed_mult=1.5)} (1.5x)")
    elif member.item in TYPE_BOOST_ITEMS:
        t_zh = TYPE_BOOST_ITEMS[member.item]
        t_disp = db.type_label(t_zh, lang)
        if member.ability == "青草製造者" and t_zh == "草":
            highlights.append(f"{member.item} + 青草製造者: 草系招式 1.56x / 青草滑梯優先度 +1")
        else:
            highlights.append(f"{member.item}: {t_disp}屬性招式 1.2x")
    elif member.item == "劇毒寶珠" and member.ability == "中毒激升" and "atk" in base_stats:
        highlights.append(f"劇毒寶珠 + 中毒激升: 觸發後等效物攻 {int(base_stats['atk'] * 1.5)} (1.5x) / 硬撐威力 140")
    elif member.item == "火焰寶珠" and member.ability == "毅力" and "atk" in base_stats:
        highlights.append(f"火焰寶珠 + 毅力: 觸發後等效物攻 {int(base_stats['atk'] * 1.5)} (無視灼傷)")
    elif member.item == "白色香草" and member.ability == "輕裝" and base_spe is not None:
        highlights.append(f"白色香草 + 輕裝: 抵消降能力後速度翻倍 → {base_spe * 2}")

    if member.ability == "濕潤之聲":
        highlights.append("濕潤之聲: 聲音類招式（如巨聲）轉為水屬性享 1.5x 本系加成")
    elif member.ability == "揚沙" and "spd" in base_stats and entry and "岩石" in entry.types:
        highlights.append(f"揚沙(沙暴): 岩石系特防 1.5x → 有效特防 {int(base_stats['spd'] * 1.5)}")

    return {
        "effective_speed": eff_spe,
        "mega": mega_payload,
        "speed_scenarios": scenarios,
        "tactical_highlights": highlights,
    }
