"""Parser for Pokémon Champions plaintext official season meta statistics (*_pdetail-*.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db


_SPREAD_LABELS: dict[str, tuple[str, ...]] = {
    "zh-Hant": ("HP", "攻", "防", "特攻", "特防", "速"),
    "zh-Hans": ("HP", "攻", "防", "特攻", "特防", "速"),
    "en": ("HP", "Atk", "Def", "SpA", "SpD", "Spe"),
    "ja": ("HP", "攻撃", "防御", "特攻", "特防", "素早"),
    "ko": ("HP", "공격", "방어", "특공", "특방", "스피드"),
}


_STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")


def _parse_hex_sp_spread(raw_spread: str) -> dict[str, int]:
    """Parse Champions hex SP spread like '20-00-14-00-0e-00' -> {'hp':32,'atk':0,'def':20,'spa':0,'spd':14,'spe':0}."""
    parts = raw_spread.split("-")
    if len(parts) != 6:
        return {}
    try:
        return {k: int(v, 16) for k, v in zip(_STAT_KEYS, parts)}
    except ValueError:
        return {}


def _format_sp_spread(raw_spread: str, lang: str = "zh-Hant") -> str:
    """Format Champions hex training spread like '20-00-14-00-0e-00' into decimal localized stat labels."""
    labels = _SPREAD_LABELS.get(lang, _SPREAD_LABELS["zh-Hant"])
    parsed = _parse_hex_sp_spread(raw_spread)
    if not parsed:
        return raw_spread
    nonzero = [f"{lbl}{parsed[k]}" for lbl, k in zip(labels, _STAT_KEYS) if parsed[k] > 0]
    return " / ".join(nonzero) if nonzero else raw_spread


class MetaStatsStore:
    """Loads cached *_pdetail-*.json files separated by battle format ('singles' _rs vs 'doubles' _rd)."""

    def __init__(self, cache_dir: str | Path = "data/meta_cache", db: PokedexDB | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.db = db or get_pokedex_db()
        self._by_format: dict[str, dict[str, dict[str, Any]]] = {"singles": {}, "doubles": {}}
        self._entries: dict[str, dict[str, Any]] = {}  # combined view for health/unmapped scans
        self.loaded_files: list[str] = []
        self.reload()

    def reload(self) -> int:
        self._by_format = {"singles": {}, "doubles": {}}
        self._entries.clear()
        self.loaded_files.clear()
        if not self.cache_dir.exists():
            return 0
        for p in sorted(self.cache_dir.glob("*pdetail*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                li = data.get("li", {})
                if isinstance(li, dict):
                    fname = p.name.lower()
                    fmt = "doubles" if "_rd" in fname else "singles"
                    self._by_format[fmt].update(li)
                    self._entries.update(li)
                    self.loaded_files.append(p.name)
            except Exception:
                continue
        return len(self._entries)

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def format_counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._by_format.items()}

    def find_unmapped_ids(self) -> dict[str, list[dict[str, Any]]]:
        """Scan loaded pdetail shards and report move/ability/item IDs missing from PokedexDB."""
        buckets: dict[str, dict[int, tuple[float, str]]] = {"moves": {}, "abilities": {}, "items": {}}
        for dex_key, raw in self._entries.items():
            dex_id = int(dex_key.split("_")[0])
            p_entry = self.db.pokemon_by_key.get(dex_key) or self.db.pokemon_by_key.get(f"{dex_id}_0")
            pname = p_entry.zh_hant if p_entry else f"#{dex_key}"

            for mid_s, pct_s in raw.get("waza", []):
                mid, pct = int(mid_s), float(pct_s)
                if mid not in self.db.move_by_id:
                    prev = buckets["moves"].get(mid)
                    if prev is None or pct > prev[0]:
                        buckets["moves"][mid] = (pct, pname)
            for aid_s, pct_s in raw.get("toku", []):
                aid, pct = int(aid_s), float(pct_s)
                if aid not in self.db.ability_by_id:
                    prev = buckets["abilities"].get(aid)
                    if prev is None or pct > prev[0]:
                        buckets["abilities"][aid] = (pct, pname)
            for iid_s, pct_s in raw.get("item", []):
                iid, pct = int(iid_s), float(pct_s)
                if iid not in self.db.item_by_id:
                    prev = buckets["items"].get(iid)
                    if prev is None or pct > prev[0]:
                        buckets["items"][iid] = (pct, pname)

        return {
            section: [
                {"id": oid, "top_pokemon": pname, "usage_pct": pct}
                for oid, (pct, pname) in sorted(items.items(), key=lambda kv: -kv[1][0])
            ]
            for section, items in buckets.items()
        }

    def get_pokemon_meta(
        self,
        dex_id: int | None,
        form_id: int = 0,
        revealed_moves: list[str] | None = None,
        battle_format: str = "singles",
        lang: str = "zh-Hant",
    ) -> dict[str, Any] | None:
        """Return structured Season M-9 moves, items, abilities, natures, and spreads in the selected language."""
        if dex_id is None:
            return None
        bucket = self._by_format.get(battle_format) or {}
        raw = (
            bucket.get(f"{dex_id}_{form_id}")
            or bucket.get(f"{dex_id}_0")
            or self._entries.get(f"{dex_id}_{form_id}")
            or self._entries.get(f"{dex_id}_0")
        )
        if not raw:
            return None
        used_format = battle_format if (f"{dex_id}_{form_id}" in bucket or f"{dex_id}_0" in bucket) else "fallback"

        revealed_set = set(revealed_moves or [])
        moves_out: list[dict[str, Any]] = []
        unrevealed_top: list[dict[str, Any]] = []
        for mid_str, pct_str in raw.get("waza", [])[:10]:
            mid = int(mid_str)
            m_entry = self.db.move_by_id.get(mid)
            canonical_name = m_entry.zh_hant if m_entry else f"#{mid}"
            display_name = m_entry.label(lang) if m_entry else f"Move#{mid}"
            row = {
                "id": mid,
                "name": display_name,
                "canonical_name": canonical_name,
                "type": self.db.type_label(m_entry.type, lang) if m_entry else None,
                "usage_pct": float(pct_str),
                "revealed": (canonical_name in revealed_set) or (display_name in revealed_set),
            }
            moves_out.append(row)
            if not row["revealed"]:
                unrevealed_top.append(row)

        items_out = []
        for iid_str, pct_str in raw.get("item", [])[:6]:
            iid = int(iid_str)
            it = self.db.item_by_id.get(iid)
            items_out.append({"id": iid, "name": it.label(lang) if it else f"Item#{iid}", "usage_pct": float(pct_str)})

        abilities_out = []
        for aid_str, pct_str in raw.get("toku", [])[:4]:
            aid = int(aid_str)
            ab = self.db.ability_by_id.get(aid)
            abilities_out.append({"id": aid, "name": ab.label(lang) if ab else f"Ability#{aid}", "usage_pct": float(pct_str)})

        natures_out = []
        for nid_str, pct_str in raw.get("seim", [])[:5]:
            nid = int(nid_str)
            na = self.db.nature_by_id.get(nid)
            natures_out.append({"id": nid, "name": na.label(lang) if na else f"Nature#{nid}", "usage_pct": float(pct_str)})

        spreads_out = [
            {
                "raw": sp,
                "label": _format_sp_spread(sp, lang=lang),
                "sp_values": _parse_hex_sp_spread(sp),
                "usage_pct": float(pct_str),
            }
            for sp, pct_str in raw.get("trai", [])[:5]
        ]

        return {
            "dex_key": f"{dex_id}_{form_id}",
            "format": used_format,
            "lang": lang,
            "top_moves": moves_out,
            "predicted_unrevealed_moves": unrevealed_top[:5],
            "top_items": items_out,
            "top_abilities": abilities_out,
            "top_natures": natures_out,
            "top_spreads": spreads_out,
        }
