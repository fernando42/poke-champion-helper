"""Level 50 competitive Speed Tier calculator and comparison helper."""

from __future__ import annotations

import math
from dataclasses import dataclass


def calc_lv50_stat(base: int, iv: int = 31, ev: int = 0, nature_mult: float = 1.0) -> int:
    """Standard Gen 3-9 Level 50 non-HP stat formula."""
    raw = math.floor(((2 * base + iv + math.floor(ev / 4)) * 50) / 100) + 5
    return int(math.floor(raw * nature_mult))


def stage_multiplier(stage: int) -> float:
    stage = max(-6, min(6, stage))
    if stage >= 0:
        return (2.0 + stage) / 2.0
    return 2.0 / (2.0 - stage)


def apply_speed_modifiers(
    speed: int,
    stage: int = 0,
    tailwind: bool = False,
    paralyzed: bool = False,
    choice_scarf: bool = False,
) -> int:
    val = float(speed) * stage_multiplier(stage)
    if choice_scarf:
        val *= 1.5
    if tailwind:
        val *= 2.0
    if paralyzed:
        val *= 0.5
    return int(math.floor(val))


@dataclass
class SpeedBenchmarks:
    name: str
    base_speed: int
    uninvested: int
    max_neutral: int
    max_positive: int
    max_scarf: int

    def to_dict(self) -> dict[str, int | str]:
        return {
            "name": self.name,
            "base_speed": self.base_speed,
            "uninvested": self.uninvested,
            "max_neutral": self.max_neutral,
            "max_positive": self.max_positive,
            "max_scarf": self.max_scarf,
        }


@dataclass
class SpeedTierComparison:
    player: SpeedBenchmarks
    opponent: SpeedBenchmarks
    trick_room: bool
    verdict: str

    def to_dict(self) -> dict:
        return {
            "player": self.player.to_dict(),
            "opponent": self.opponent.to_dict(),
            "trick_room": self.trick_room,
            "verdict": self.verdict,
        }


def compute_speed_benchmarks(
    name: str,
    base_speed: int,
    stage: int = 0,
    tailwind: bool = False,
    paralyzed: bool = False,
) -> SpeedBenchmarks:
    s0 = apply_speed_modifiers(calc_lv50_stat(base_speed, 31, 0, 1.0), stage, tailwind, paralyzed)
    s252 = apply_speed_modifiers(calc_lv50_stat(base_speed, 31, 252, 1.0), stage, tailwind, paralyzed)
    s252p = apply_speed_modifiers(calc_lv50_stat(base_speed, 31, 252, 1.1), stage, tailwind, paralyzed)
    s_scarf = apply_speed_modifiers(calc_lv50_stat(base_speed, 31, 252, 1.1), stage, tailwind, paralyzed, choice_scarf=True)
    return SpeedBenchmarks(
        name=name,
        base_speed=base_speed,
        uninvested=s0,
        max_neutral=s252,
        max_positive=s252p,
        max_scarf=s_scarf,
    )


def compare_speed_tiers(
    player_name: str,
    player_base_spe: int,
    opp_name: str,
    opp_base_spe: int,
    player_stage: int = 0,
    opp_stage: int = 0,
    player_tailwind: bool = False,
    opp_tailwind: bool = False,
    player_paralyzed: bool = False,
    opp_paralyzed: bool = False,
    trick_room: bool = False,
) -> SpeedTierComparison:
    p = compute_speed_benchmarks(player_name, player_base_spe, player_stage, player_tailwind, player_paralyzed)
    o = compute_speed_benchmarks(opp_name, opp_base_spe, opp_stage, opp_tailwind, opp_paralyzed)

    if trick_room:
        if p.max_positive < o.uninvested:
            verdict = "戲法空間下：我方必先手"
        elif o.max_positive < p.uninvested:
            verdict = "戲法空間下：對手必先手"
        else:
            verdict = "戲法空間下：視雙方減速配置決定先後手"
    else:
        if p.uninvested > o.max_positive:
            verdict = "我方無速也快過對手極速（需防對手圍巾）"
        elif p.max_positive > o.max_positive:
            verdict = f"我方極速 ({p.max_positive}) 快過對手極速 ({o.max_positive})"
        elif p.max_positive == o.max_positive:
            verdict = f"雙方極速同速 ({p.max_positive})，極速對拼"
        elif p.max_positive > o.uninvested:
            verdict = f"對手極速 ({o.max_positive}) 較快，但我方極速 ({p.max_positive}) 可超對手無速 ({o.uninvested})"
        else:
            verdict = f"對手無速 ({o.uninvested}) 仍快過我方極速 ({p.max_positive})"

    return SpeedTierComparison(player=p, opponent=o, trick_room=trick_room, verdict=verdict)
