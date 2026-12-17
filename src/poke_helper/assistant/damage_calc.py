"""Level 50 Pokémon damage calculator and observed-damage reverse-inference helper."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from poke_helper.assistant.battle_mechanics import (
    normalize_status,
    normalize_terrain,
    normalize_weather,
    resolve_damage_modifiers,
)
from poke_helper.assistant.speed_calc import calc_champions_hp, calc_champions_stat, calc_lv50_stat
from poke_helper.assistant.type_chart import type_effectiveness


def calc_lv50_hp(base_hp: int, iv: int = 31, ev: int = 0) -> int:
    if base_hp == 1:
        return 1
    return math.floor(((2 * base_hp + iv + math.floor(ev / 4)) * 50) / 100) + 60


def _stage_mult(stage: int) -> float:
    s = max(-6, min(6, stage))
    return (2 + s) / 2.0 if s >= 0 else 2.0 / (2 - s)


def _norm_weather(weather: str | None) -> str:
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


def _is_type(val: str, zh: str, en: str) -> bool:
    s = (val or "").strip().lower()
    return s == zh.lower() or s == en.lower()


def _norm_terrain(terrain: str | None) -> str:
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


@dataclass
class DamageResult:
    move_name: str
    min_dmg: int
    max_dmg: int
    defender_hp: int
    min_pct: float
    max_pct: float
    effectiveness: float
    ko_summary: str
    ko_at_current_hp: str | None = None
    applied_modifiers: dict[str, float | str | bool] = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = {
            "move_name": self.move_name,
            "min_dmg": self.min_dmg,
            "max_dmg": self.max_dmg,
            "defender_hp": self.defender_hp,
            "min_pct": self.min_pct,
            "max_pct": self.max_pct,
            "effectiveness": self.effectiveness,
            "ko_summary": self.ko_summary,
        }
        if self.ko_at_current_hp is not None:
            out["ko_at_current_hp"] = self.ko_at_current_hp
        if self.applied_modifiers:
            out["applied_modifiers"] = self.applied_modifiers
        return out


def calculate_damage(
    move_name: str,
    move_type: str,
    move_category: str,  # "physical" | "special" | "status"
    move_power: int,
    attacker_types: tuple[str, ...] | list[str],
    attacker_base_offense: int,
    defender_types: tuple[str, ...] | list[str],
    defender_base_hp: int,
    defender_base_defense: int,
    attacker_ev: int = 252,
    attacker_nature: float = 1.0,
    defender_hp_ev: int = 0,
    defender_def_ev: int = 0,
    defender_nature: float = 1.0,
    attacker_stat_override: int | None = None,
    defender_def_override: int | None = None,
    defender_hp_override: int | None = None,
    attacker_sp: int | None = None,
    defender_hp_sp: int | None = None,
    defender_def_sp: int | None = None,
    attacker_stage: int = 0,
    defender_stage: int = 0,
    weather: str | None = None,
    terrain: str | None = None,
    has_screen: bool = False,
    battle_format: str = "singles",
    defender_assault_vest: bool = False,
    defender_current_hp_pct: float | None = None,
    item_mult: float = 1.0,
    weather_mult: float | None = None,
    is_doubles_spread: bool = False,
    is_crit: bool = False,
    is_burned: bool = False,
    level: int = 50,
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
    canonical_move_name: str | None = None,
) -> DamageResult:
    """Compute exact 16-roll Level 50 Pokémon damage range with items, abilities, weather, terrain, stages, screens & SP."""
    if defender_hp_override is not None:
        def_hp = defender_hp_override
    elif defender_hp_sp is not None:
        def_hp = calc_champions_hp(defender_base_hp, defender_hp_sp)
    else:
        def_hp = calc_lv50_hp(defender_base_hp, 31, defender_hp_ev)

    if move_category == "status" or move_power <= 0:
        return DamageResult(move_name, 0, 0, def_hp, 0.0, 0.0, 1.0, "變化招式")

    eff_defender_item = defender_item or ("突擊背心" if defender_assault_vest else None)
    eff_attacker_status = attacker_status or ("灼傷" if is_burned else None)
    mech = resolve_damage_modifiers(
        move_name=move_name,
        canonical_move_name=canonical_move_name,
        move_type=move_type,
        move_category=move_category,
        move_power=move_power,
        attacker_types=attacker_types,
        defender_types=defender_types,
        attacker_item=attacker_item,
        defender_item=eff_defender_item,
        attacker_ability=attacker_ability,
        defender_ability=defender_ability,
        attacker_status=eff_attacker_status,
        defender_status=defender_status,
        attacker_item_consumed=attacker_item_consumed,
        defender_item_consumed=defender_item_consumed,
        attacker_volatiles=attacker_volatiles,
        defender_volatiles=defender_volatiles,
        weather=weather,
        terrain=terrain,
        defender_hp_pct=defender_current_hp_pct,
        is_crit=is_crit,
    )
    if mech["immune_reason"]:
        return DamageResult(
            move_name,
            0,
            0,
            def_hp,
            0.0,
            0.0,
            0.0,
            f"無效 ({mech['immune_reason']})",
            applied_modifiers={"immune": mech["immune_reason"]},
        )

    eff = mech["effectiveness"]
    if eff == 0.0:
        return DamageResult(move_name, 0, 0, def_hp, 0.0, 0.0, 0.0, "無效 (0x)")

    if attacker_stat_override is not None:
        atk_stat = attacker_stat_override
    elif attacker_sp is not None:
        atk_stat = calc_champions_stat(attacker_base_offense, attacker_sp, attacker_nature)
    else:
        atk_stat = calc_lv50_stat(attacker_base_offense, 31, attacker_ev, attacker_nature)

    if defender_def_override is not None:
        def_stat = defender_def_override
    elif defender_def_sp is not None:
        def_stat = calc_champions_stat(defender_base_defense, defender_def_sp, defender_nature)
    else:
        def_stat = calc_lv50_stat(defender_base_defense, 31, defender_def_ev, defender_nature)

    # Apply offensive & defensive stat stages (critical hits ignore atk drops & def boosts)
    eff_atk_stage = max(0, attacker_stage) if is_crit else attacker_stage
    eff_def_stage = min(0, defender_stage) if is_crit else defender_stage
    if eff_atk_stage != 0:
        atk_stat = max(1, math.floor(atk_stat * _stage_mult(eff_atk_stage)))
    if eff_def_stage != 0:
        def_stat = max(1, math.floor(def_stat * _stage_mult(eff_def_stage)))

    # Offensive & defensive ability/item stat multipliers
    if mech["atk_stat_mult"] != 1.0:
        atk_stat = max(1, math.floor(atk_stat * mech["atk_stat_mult"]))
    if mech["def_stat_mult"] != 1.0:
        def_stat = max(1, math.floor(def_stat * mech["def_stat_mult"]))

    # Weather defense boosts (Sandstorm boosts Rock SpD 1.5x; Snow boosts Ice Def 1.5x)
    w_norm = "" if mech["weather_negated"] else normalize_weather(weather)
    if w_norm == "sand" and move_category == "special" and any(_is_type(t, "岩石", "rock") for t in defender_types):
        def_stat = math.floor(def_stat * 1.5)
    elif w_norm == "snow" and move_category == "physical" and any(_is_type(t, "冰", "ice") for t in defender_types):
        def_stat = math.floor(def_stat * 1.5)

    # Weather & Terrain power/damage multipliers
    eff_move_type = mech["effective_move_type"]
    if weather_mult is not None:
        eff_weather_mult = weather_mult
    elif w_norm == "sun":
        eff_weather_mult = 1.5 if _is_type(eff_move_type, "火", "fire") else (0.5 if _is_type(eff_move_type, "水", "water") else 1.0)
    elif w_norm == "rain":
        eff_weather_mult = 1.5 if _is_type(eff_move_type, "水", "water") else (0.5 if _is_type(eff_move_type, "火", "fire") else 1.0)
    else:
        eff_weather_mult = 1.0

    t_norm = normalize_terrain(terrain)
    terrain_mult = 1.0
    if t_norm == "electric" and _is_type(eff_move_type, "電", "electric"):
        terrain_mult = 1.3
    elif t_norm == "grassy":
        mv_check = canonical_move_name or move_name
        if _is_type(eff_move_type, "草", "grass"):
            terrain_mult = 1.3
        elif mv_check in ("地震", "重踏", "Earthquake", "Bulldoze", "じしん", "じならし", "지진", "땅고르기"):
            terrain_mult = 0.5
    elif t_norm == "psychic" and _is_type(eff_move_type, "超能力", "psychic"):
        terrain_mult = 1.3
    elif t_norm == "misty" and _is_type(eff_move_type, "龍", "dragon"):
        terrain_mult = 0.5

    screen_mult = 1.0
    if has_screen and not is_crit:
        screen_mult = 0.667 if (is_doubles_spread or battle_format == "doubles") else 0.5

    effective_power = max(1, math.floor(mech["effective_move_power"] * terrain_mult * mech["ability_power_mult"]))
    base = math.floor(math.floor(math.floor(2 * level / 5 + 2) * effective_power * atk_stat / max(def_stat, 1)) / 50) + 2

    spread_mult = 0.75 if is_doubles_spread else 1.0
    stab = mech["stab_mult"]
    crit = 1.5 if is_crit else 1.0
    burn_active = (is_burned or normalize_status(eff_attacker_status) == "burn") and move_category == "physical" and not is_crit and not mech["ignore_burn"]
    burn = 0.5 if burn_active else 1.0
    eff_item_mult = item_mult if item_mult != 1.0 else mech["item_mult"]
    def_dmg_mult = mech["def_damage_mult"] * mech["resist_berry_mult"]

    rolls: list[int] = []
    for r in range(85, 101):
        d = math.floor(base * spread_mult)
        d = math.floor(d * eff_weather_mult)
        d = math.floor(d * crit)
        d = math.floor(d * r / 100)
        d = math.floor(d * stab)
        d = math.floor(d * eff)
        d = math.floor(d * burn)
        d = math.floor(d * screen_mult)
        d = math.floor(d * eff_item_mult)
        if def_dmg_mult != 1.0:
            d = math.floor(d * def_dmg_mult)
        rolls.append(max(1, d))

    min_d, max_d = rolls[0], rolls[-1]
    min_pct = round(100.0 * min_d / max(def_hp, 1), 1)
    max_pct = round(100.0 * max_d / max(def_hp, 1), 1)

    def _classify_ko(target_hp: int) -> str:
        if target_hp <= 0:
            return "已倒下"
        if min_d >= target_hp:
            s = "確定 1 擊倒 (OHKO)"
        elif max_d >= target_hp:
            ohko_rolls = sum(1 for x in rolls if x >= target_hp)
            s = f"亂數 1 擊倒 ({round(100 * ohko_rolls / 16, 1)}%)"
        elif min_d * 2 >= target_hp:
            s = "確定 2 擊倒 (2HKO)"
        elif max_d * 2 >= target_hp:
            s = "亂數 2 擊倒"
        elif min_d * 3 >= target_hp:
            s = "確定 3 擊倒 (3HKO)"
        else:
            s = "3 擊以上"
        if mech["survival_note"] and max_d >= target_hp:
            s += f" [{mech['survival_note']}]"
        return s

    ko = _classify_ko(def_hp)
    ko_cur: str | None = None
    if defender_current_hp_pct is not None:
        cur_hp_est = max(1, math.ceil(def_hp * max(0.0, min(100.0, defender_current_hp_pct)) / 100.0))
        ko_cur = f"殘血 {defender_current_hp_pct:.0f}% 下：{_classify_ko(cur_hp_est)}"

    mods: dict[str, float | str | bool] = {}
    if spread_mult != 1.0:
        mods["doubles_spread"] = spread_mult
    if eff_weather_mult != 1.0 or (w_norm in ("sand", "snow")):
        mods["weather"] = w_norm or eff_weather_mult
    if terrain_mult != 1.0:
        mods["terrain_mult"] = terrain_mult
    if screen_mult != 1.0:
        mods["screen_mult"] = screen_mult
    if eff_defender_item == "突擊背心" and not defender_item_consumed and move_category == "special":
        mods["assault_vest"] = True
    if attacker_stage != 0:
        mods["attacker_stage"] = attacker_stage
    if defender_stage != 0:
        mods["defender_stage"] = defender_stage
    if eff_item_mult != 1.0:
        mods["item_mult"] = eff_item_mult
    if burn != 1.0:
        mods["burn"] = True
    if is_crit:
        mods["crit"] = True
    if mech["notes"]:
        mods["mechanics"] = " / ".join(mech["notes"])
    if mech["survival_note"]:
        mods["survival_note"] = mech["survival_note"]

    return DamageResult(
        move_name=move_name,
        min_dmg=min_d,
        max_dmg=max_d,
        defender_hp=def_hp,
        min_pct=min_pct,
        max_pct=max_pct,
        effectiveness=eff,
        ko_summary=ko,
        ko_at_current_hp=ko_cur,
        applied_modifiers=mods,
    )


def reverse_infer_offense(
    observed_damage: int,
    move_name: str,
    move_type: str,
    move_category: str,
    move_power: int,
    attacker_types: tuple[str, ...] | list[str],
    attacker_base_offense: int,
    defender_types: tuple[str, ...] | list[str],
    defender_base_hp: int,
    defender_base_defense: int,
    defender_hp_override: int | None = None,
    defender_def_override: int | None = None,
    is_doubles_spread: bool = False,
    is_crit: bool = False,
) -> list[dict]:
    """Check which standard attacker investment/item presets can produce observed_damage."""
    presets = [
        ("無攻 (0 EV / 1.0x)", 0, 1.0, 1.0),
        ("滿攻修正無 (252 EV / 1.0x)", 252, 1.0, 1.0),
        ("極攻 (252 EV / 1.1x)", 252, 1.1, 1.0),
        ("極攻 + 生命寶珠 (1.3x)", 252, 1.1, 1.3),
        ("滿攻 + 講究眼鏡/頭帶 (1.5x)", 252, 1.0, 1.5),
        ("極攻 + 講究眼鏡/頭帶 (1.5x)", 252, 1.1, 1.5),
    ]
    matches: list[dict] = []
    for label, ev, nat, item_m in presets:
        res = calculate_damage(
            move_name=move_name,
            move_type=move_type,
            move_category=move_category,
            move_power=move_power,
            attacker_types=attacker_types,
            attacker_base_offense=attacker_base_offense,
            defender_types=defender_types,
            defender_base_hp=defender_base_hp,
            defender_base_defense=defender_base_defense,
            attacker_ev=ev,
            attacker_nature=nat,
            defender_hp_override=defender_hp_override,
            defender_def_override=defender_def_override,
            item_mult=item_m,
            is_doubles_spread=is_doubles_spread,
            is_crit=is_crit,
        )
        if res.min_dmg <= observed_damage <= res.max_dmg:
            matches.append({"preset": label, "range": f"{res.min_dmg}-{res.max_dmg}", "pct": f"{res.min_pct}%-{res.max_pct}%"})
    return matches
