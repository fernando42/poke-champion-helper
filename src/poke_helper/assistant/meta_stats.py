"""Parser for Pokémon Champions plaintext official season meta statistics (*_pdetail-*.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db


def _format_sp_spread(raw_spread: str) -> str:
    """Format Champions training spread like '20-00-20-00-02-00' into readable stats."""
    labels = ("HP", "攻", "防", "特攻", "特防", "速")
    parts = raw_spread.split("-")
    if len(parts) != 6:
        return raw_spread
    nonzero = [f"{lbl}{int(val)}" for lbl, val in zip(labels, parts) if val.isdigit() and int(val) > 0]
    return " / ".join(nonzero) if nonzero else raw_spread


class MetaStatsStore:
    """Loads all cached *_pdetail-*.json files and serves season usage insights."""

    def __init__(self, cache_dir: str | Path = "data/meta_cache", db: PokedexDB | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.db = db or get_pokedex_db()
        self._entries: dict[str, dict[str, Any]] = {}
        self.loaded_files: list[str] = []
        self.reload()

    def reload(self) -> int:
        self._entries.clear()
        self.loaded_files.clear()
        if not self.cache_dir.exists():
            return 0
        for p in sorted(self.cache_dir.glob("*pdetail*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                li = data.get("li", {})
                if isinstance(li, dict):
                    self._entries.update(li)
                    self.loaded_files.append(p.name)
            except Exception:
                continue
        return len(self._entries)

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def get_pokemon_meta(
        self,
        dex_id: int | None,
        form_id: int = 0,
        revealed_moves: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Return structured Season M-9 moves, items, abilities, natures, and spreads for a Pokémon."""
        if dex_id is None:
            return None
        # Mega forms share their base form stats in pdetail (dex_id_0)
        raw = self._entries.get(f"{dex_id}_{form_id}") or self._entries.get(f"{dex_id}_0")
        if not raw:
            return None

        revealed_set = set(revealed_moves or [])
        moves_out: list[dict[str, Any]] = []
        unrevealed_top: list[dict[str, Any]] = []
        for mid_str, pct_str in raw.get("waza", [])[:10]:
            mid = int(mid_str)
            m_entry = self.db.move_by_id.get(mid)
            name = m_entry.zh_hant if m_entry else f"招式#{mid}"
            row = {
                "id": mid,
                "name": name,
                "type": m_entry.type if m_entry else None,
                "usage_pct": float(pct_str),
                "revealed": name in revealed_set,
            }
            moves_out.append(row)
            if not row["revealed"]:
                unrevealed_top.append(row)

        items_out = []
        for iid_str, pct_str in raw.get("item", [])[:6]:
            iid = int(iid_str)
            it = self.db.item_by_id.get(iid)
            items_out.append({"id": iid, "name": it.zh_hant if it else f"道具#{iid}", "usage_pct": float(pct_str)})

        abilities_out = []
        for aid_str, pct_str in raw.get("toku", [])[:4]:
            aid = int(aid_str)
            ab = self.db.ability_by_id.get(aid)
            abilities_out.append({"id": aid, "name": ab.zh_hant if ab else f"特性#{aid}", "usage_pct": float(pct_str)})

        natures_out = []
        for nid_str, pct_str in raw.get("seim", [])[:5]:
            nid = int(nid_str)
            na = self.db.nature_by_id.get(nid)
            natures_out.append({"id": nid, "name": na.zh_hant if na else f"性格#{nid}", "usage_pct": float(pct_str)})

        spreads_out = [
            {"raw": sp, "label": _format_sp_spread(sp), "usage_pct": float(pct_str)}
            for sp, pct_str in raw.get("trai", [])[:5]
        ]

        return {
            "dex_key": f"{dex_id}_{form_id}",
            "top_moves": moves_out,
            "predicted_unrevealed_moves": unrevealed_top[:5],
            "top_items": items_out,
            "top_abilities": abilities_out,
            "top_natures": natures_out,
            "top_spreads": spreads_out,
        }
