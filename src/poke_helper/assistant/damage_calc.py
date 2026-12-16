"""Level 50 Pokémon damage calculator and observed-damage reverse-inference helper."""

from __future__ import annotations

import math
from dataclasses import dataclass

from poke_helper.assistant.speed_calc import calc_lv50_stat
from poke_helper.assistant.type_chart import type_effectiveness


def calc_lv50_hp(base_hp: int, iv: int = 31, ev: int = 0) -> int:
    if base_hp == 1:
        return 1
    return math.floor(((2 * base_hp + iv + math.floor(ev / 4)) * 50) / 100) + 60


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

    def to_dict(self) -> dict:
        return {
            "move_name": self.move_name,
            "min_dmg": self.min_dmg,
            "max_dmg": self.max_dmg,
            "defender_hp": self.defender_hp,
            "min_pct": self.min_pct,
            "max_pct": self.max_pct,
            "effectiveness": self.effectiveness,
            "ko_summary": self.ko_summary,
        }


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
    item_mult: float = 1.0,
    weather_mult: float = 1.0,
    is_doubles_spread: bool = False,
    is_crit: bool = False,
    is_burned: bool = False,
    level: int = 50,
) -> DamageResult:
    """Compute exact 16-roll Level 50 Pokémon damage range."""
    def_hp = defender_hp_override or calc_lv50_hp(defender_base_hp, 31, defender_hp_ev)
    if move_category == "status" or move_power <= 0:
        return DamageResult(move_name, 0, 0, def_hp, 0.0, 0.0, 1.0, "變化招式")

    eff = type_effectiveness(move_type, defender_types)
    if eff == 0.0:
        return DamageResult(move_name, 0, 0, def_hp, 0.0, 0.0, 0.0, "無效 (0x)")

    atk_stat = attacker_stat_override or calc_lv50_stat(attacker_base_offense, 31, attacker_ev, attacker_nature)
    def_stat = defender_def_override or calc_lv50_stat(defender_base_defense, 31, defender_def_ev, defender_nature)

    base = math.floor(math.floor(math.floor(2 * level / 5 + 2) * move_power * atk_stat / max(def_stat, 1)) / 50) + 2

    spread_mult = 0.75 if is_doubles_spread else 1.0
    stab = 1.5 if move_type in attacker_types else 1.0
    crit = 1.5 if is_crit else 1.0
    burn = 0.5 if (is_burned and move_category == "physical" and not is_crit) else 1.0

    rolls: list[int] = []
    for r in range(85, 101):
        d = math.floor(base * spread_mult)
        d = math.floor(d * weather_mult)
        d = math.floor(d * crit)
        d = math.floor(d * r / 100)
        d = math.floor(d * stab)
        d = math.floor(d * eff)
        d = math.floor(d * burn)
        d = math.floor(d * item_mult)
        rolls.append(max(1, d))

    min_d, max_d = rolls[0], rolls[-1]
    min_pct = round(100.0 * min_d / max(def_hp, 1), 1)
    max_pct = round(100.0 * max_d / max(def_hp, 1), 1)

    if min_d >= def_hp:
        ko = "確定 1 擊倒 (OHKO)"
    elif max_d >= def_hp:
        ohko_rolls = sum(1 for x in rolls if x >= def_hp)
        ko = f"亂數 1 擊倒 ({round(100 * ohko_rolls / 16, 1)}%)"
    elif min_d * 2 >= def_hp:
        ko = "確定 2 擊倒 (2HKO)"
    elif max_d * 2 >= def_hp:
        ko = "亂數 2 擊倒"
    elif min_d * 3 >= def_hp:
        ko = "確定 3 擊倒 (3HKO)"
    else:
        ko = "3 擊以上"

    return DamageResult(
        move_name=move_name,
        min_dmg=min_d,
        max_dmg=max_d,
        defender_hp=def_hp,
        min_pct=min_pct,
        max_pct=max_pct,
        effectiveness=eff,
        ko_summary=ko,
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
