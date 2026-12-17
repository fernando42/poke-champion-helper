"""Level 50 competitive Speed Tier calculator and comparison helper."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def calc_lv50_stat(base: int, iv: int = 31, ev: int = 0, nature_mult: float = 1.0) -> int:
    """Standard Gen 3-9 Level 50 non-HP stat formula."""
    raw = math.floor(((2 * base + iv + math.floor(ev / 4)) * 50) / 100) + 5
    return int(math.floor(raw * nature_mult))


def calc_champions_hp(base_hp: int, sp: int = 0) -> int:
    """Pokémon Champions Level 50 HP formula using 0-32 Training SP (IV=31 equivalent)."""
    if base_hp == 1:
        return 1
    sp_clamped = max(0, min(32, int(sp)))
    return base_hp + 75 + sp_clamped


def calc_champions_stat(base: int, sp: int = 0, nature_mult: float = 1.0) -> int:
    """Pokémon Champions Level 50 non-HP stat formula using 0-32 Training SP."""
    sp_clamped = max(0, min(32, int(sp)))
    return int(math.floor((base + 20 + sp_clamped) * nature_mult))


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
    item_speed_mult: float = 1.0,
    ability_speed_mult: float = 1.0,
    ignore_paralysis_drop: bool = False,
) -> int:
    val = float(speed) * stage_multiplier(stage)
    eff_item_mult = 1.5 if choice_scarf and item_speed_mult == 1.0 else item_speed_mult
    val *= eff_item_mult
    val *= ability_speed_mult
    if tailwind:
        val *= 2.0
    if paralyzed and not ignore_paralysis_drop:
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
    exact_speed: int | None = None
    active_modifiers: list[str] = field(default_factory=list)
    is_mega_preview: bool = False

    def to_dict(self) -> dict:
        out: dict = {
            "name": self.name,
            "base_speed": self.base_speed,
            "uninvested": self.uninvested,
            "max_neutral": self.max_neutral,
            "max_positive": self.max_positive,
            "max_scarf": self.max_scarf,
            "exact_speed": self.exact_speed,
        }
        if self.active_modifiers:
            out["active_modifiers"] = list(self.active_modifiers)
        if self.is_mega_preview:
            out["is_mega_preview"] = True
        return out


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
    exact_speed: int | None = None,
    choice_scarf: bool = False,
    item_speed_mult: float = 1.0,
    ability_speed_mult: float = 1.0,
    ignore_paralysis_drop: bool = False,
    active_modifiers: list[str] | None = None,
    is_mega_preview: bool = False,
) -> SpeedBenchmarks:
    s0 = apply_speed_modifiers(
        calc_lv50_stat(base_speed, 31, 0, 1.0),
        stage,
        tailwind,
        paralyzed,
        ability_speed_mult=ability_speed_mult,
        ignore_paralysis_drop=ignore_paralysis_drop,
    )
    s252 = apply_speed_modifiers(
        calc_lv50_stat(base_speed, 31, 252, 1.0),
        stage,
        tailwind,
        paralyzed,
        ability_speed_mult=ability_speed_mult,
        ignore_paralysis_drop=ignore_paralysis_drop,
    )
    s252p = apply_speed_modifiers(
        calc_lv50_stat(base_speed, 31, 252, 1.1),
        stage,
        tailwind,
        paralyzed,
        ability_speed_mult=ability_speed_mult,
        ignore_paralysis_drop=ignore_paralysis_drop,
    )
    s_scarf = apply_speed_modifiers(
        calc_lv50_stat(base_speed, 31, 252, 1.1),
        stage,
        tailwind,
        paralyzed,
        choice_scarf=True,
        ability_speed_mult=ability_speed_mult,
        ignore_paralysis_drop=ignore_paralysis_drop,
    )
    eff_exact = (
        apply_speed_modifiers(
            exact_speed,
            stage,
            tailwind,
            paralyzed,
            choice_scarf=choice_scarf,
            item_speed_mult=item_speed_mult,
            ability_speed_mult=ability_speed_mult,
            ignore_paralysis_drop=ignore_paralysis_drop,
        )
        if exact_speed is not None
        else None
    )
    return SpeedBenchmarks(
        name=name,
        base_speed=base_speed,
        uninvested=s0,
        max_neutral=s252,
        max_positive=s252p,
        max_scarf=s_scarf,
        exact_speed=eff_exact,
        active_modifiers=list(active_modifiers or []),
        is_mega_preview=is_mega_preview,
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
    player_exact_speed: int | None = None,
    player_choice_scarf: bool = False,
    player_item_speed_mult: float = 1.0,
    opp_item_speed_mult: float = 1.0,
    player_ability_speed_mult: float = 1.0,
    opp_ability_speed_mult: float = 1.0,
    player_ignore_paralysis: bool = False,
    opp_ignore_paralysis: bool = False,
    player_modifiers: list[str] | None = None,
    opp_modifiers: list[str] | None = None,
) -> SpeedTierComparison:
    p = compute_speed_benchmarks(
        player_name,
        player_base_spe,
        player_stage,
        player_tailwind,
        player_paralyzed,
        exact_speed=player_exact_speed,
        choice_scarf=player_choice_scarf,
        item_speed_mult=player_item_speed_mult,
        ability_speed_mult=player_ability_speed_mult,
        ignore_paralysis_drop=player_ignore_paralysis,
        active_modifiers=player_modifiers,
    )
    o = compute_speed_benchmarks(
        opp_name,
        opp_base_spe,
        opp_stage,
        opp_tailwind,
        opp_paralyzed,
        item_speed_mult=opp_item_speed_mult,
        ability_speed_mult=opp_ability_speed_mult,
        ignore_paralysis_drop=opp_ignore_paralysis,
        active_modifiers=opp_modifiers,
    )

    if p.exact_speed is not None:
        my_spe = p.exact_speed
        if trick_room:
            if my_spe < o.uninvested:
                verdict = f"戲法空間下：我方實速 ({my_spe}) 慢於對手無速 ({o.uninvested})，必定先手"
            elif my_spe > o.max_positive:
                verdict = f"戲法空間下：我方實速 ({my_spe}) 快於對手極速 ({o.max_positive})，必定後手"
            else:
                verdict = f"戲法空間下：我方實速 ({my_spe}) 對比對手區間 ({o.uninvested}–{o.max_positive})"
        else:
            if my_spe > o.max_positive:
                verdict = f"我方實速 ({my_spe}) 快過對手極速 ({o.max_positive})（需防對手圍巾 {o.max_scarf}）"
            elif my_spe == o.max_positive:
                verdict = f"我方實速 ({my_spe}) 與對手極速 ({o.max_positive}) 同速"
            elif my_spe > o.max_neutral:
                verdict = f"我方實速 ({my_spe}) 快過對手滿速 ({o.max_neutral})，慢於極速 ({o.max_positive})"
            elif my_spe > o.uninvested:
                verdict = f"我方實速 ({my_spe}) 快過對手無速 ({o.uninvested})，慢於滿速 ({o.max_neutral})"
            elif my_spe == o.uninvested:
                verdict = f"我方實速 ({my_spe}) 與對手無速 ({o.uninvested}) 同速"
            else:
                verdict = f"對手無速 ({o.uninvested}) 仍快過我方實速 ({my_spe})"
    elif trick_room:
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
