"""Complete 18-type Pokémon effectiveness chart (Traditional Chinese type names)."""

from __future__ import annotations

ALL_TYPES: tuple[str, ...] = (
    "一般",
    "火",
    "水",
    "電",
    "草",
    "冰",
    "格鬥",
    "毒",
    "地面",
    "飛行",
    "超能力",
    "蟲",
    "岩石",
    "幽靈",
    "龍",
    "惡",
    "鋼",
    "妖精",
)

# Sparse chart: only non-1.0 multipliers are listed.
_CHART: dict[str, dict[str, float]] = {
    "一般": {"岩石": 0.5, "幽靈": 0.0, "鋼": 0.5},
    "火": {"火": 0.5, "水": 0.5, "草": 2.0, "冰": 2.0, "蟲": 2.0, "岩石": 0.5, "龍": 0.5, "鋼": 2.0},
    "水": {"火": 2.0, "水": 0.5, "草": 0.5, "地面": 2.0, "岩石": 2.0, "龍": 0.5},
    "電": {"水": 2.0, "電": 0.5, "草": 0.5, "地面": 0.0, "飛行": 2.0, "龍": 0.5},
    "草": {"火": 0.5, "水": 2.0, "草": 0.5, "毒": 0.5, "地面": 2.0, "飛行": 0.5, "蟲": 0.5, "岩石": 2.0, "龍": 0.5, "鋼": 0.5},
    "冰": {"火": 0.5, "水": 0.5, "草": 2.0, "冰": 0.5, "地面": 2.0, "飛行": 2.0, "龍": 2.0, "鋼": 0.5},
    "格鬥": {"一般": 2.0, "冰": 2.0, "毒": 0.5, "飛行": 0.5, "超能力": 0.5, "蟲": 0.5, "岩石": 2.0, "幽靈": 0.0, "惡": 2.0, "鋼": 2.0, "妖精": 0.5},
    "毒": {"草": 2.0, "毒": 0.5, "地面": 0.5, "岩石": 0.5, "幽靈": 0.5, "鋼": 0.0, "妖精": 2.0},
    "地面": {"火": 2.0, "電": 2.0, "草": 0.5, "毒": 2.0, "飛行": 0.0, "蟲": 0.5, "岩石": 2.0, "鋼": 2.0},
    "飛行": {"電": 0.5, "草": 2.0, "格鬥": 2.0, "蟲": 2.0, "岩石": 0.5, "鋼": 0.5},
    "超能力": {"格鬥": 2.0, "毒": 2.0, "超能力": 0.5, "惡": 0.0, "鋼": 0.5},
    "蟲": {"火": 0.5, "草": 2.0, "格鬥": 0.5, "毒": 0.5, "飛行": 0.5, "超能力": 2.0, "幽靈": 0.5, "惡": 2.0, "鋼": 0.5, "妖精": 0.5},
    "岩石": {"火": 2.0, "冰": 2.0, "格鬥": 0.5, "地面": 0.5, "飛行": 2.0, "蟲": 2.0, "鋼": 0.5},
    "幽靈": {"一般": 0.0, "超能力": 2.0, "幽靈": 2.0, "惡": 0.5},
    "龍": {"龍": 2.0, "鋼": 0.5, "妖精": 0.0},
    "惡": {"格鬥": 0.5, "超能力": 2.0, "幽靈": 2.0, "惡": 0.5, "妖精": 0.5},
    "鋼": {"火": 0.5, "水": 0.5, "電": 0.5, "冰": 2.0, "岩石": 2.0, "鋼": 0.5, "妖精": 2.0},
    "妖精": {"火": 0.5, "格鬥": 2.0, "毒": 0.5, "龍": 2.0, "惡": 2.0, "鋼": 0.5},
}


def type_effectiveness(attack_type: str, defender_types: tuple[str, ...] | list[str]) -> float:
    """Compute combined multiplier of attack_type against 1 or 2 defender types."""
    row = _CHART.get(attack_type, {})
    mult = 1.0
    for dtype in defender_types:
        mult *= row.get(dtype, 1.0)
    return mult


def defensive_profile(defender_types: tuple[str, ...] | list[str]) -> dict[str, list[str]]:
    """Group all 18 attacking types into 4x, 2x, 0.5x, 0.25x, and 0x buckets."""
    buckets: dict[str, list[str]] = {"4x": [], "2x": [], "0.5x": [], "0.25x": [], "0x": []}
    for atk in ALL_TYPES:
        m = type_effectiveness(atk, defender_types)
        if m == 4.0:
            buckets["4x"].append(atk)
        elif m == 2.0:
            buckets["2x"].append(atk)
        elif m == 0.5:
            buckets["0.5x"].append(atk)
        elif m == 0.25:
            buckets["0.25x"].append(atk)
        elif m == 0.0:
            buckets["0x"].append(atk)
    return buckets
