"""Static Pokédex, move, item, ability, and nature dataset with Traditional Chinese fuzzy matching."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import yaml

# Common OCR Traditional/Simplified & visually-similar character normalization map
_OCR_CHAR_NORM = str.maketrans(
    {
        "狮": "獅",
        "龙": "龍",
        "鲨": "鯊",
        "陆": "陸",
        "猫": "貓",
        "斩": "斬",
        "鳄": "鱷",
        "声": "聲",
        "纹": "紋",
        "炽": "熾",
        "飞": "飛",
        "进": "進",
        "级": "級",
        "战": "戰",
        "对": "對",
        "击": "擊",
        "撃": "擊",
        "袭": "襲",
        "街": "衝",
        "惠": "惡",
        "豫": "釁",
        "骤": "釁",
        "租": "粗",
        "居": "膚",
        "模": "樸",
        "撑": "撐",
        "闪": "閃",
        "宝": "寶",
        "实": "寶",
        "剧": "劇",
        "毒": "毒",
        "恶": "惡",
        "钢": "鋼",
        "电": "電",
        "风": "風",
        "冻": "凍",
        "气": "氣",
        "势": "勢",
        "带": "帶",
        "围": "圍",
        "讲": "講",
        "头": "頭",
        "剩": "剩",
        "东": "東",
        "脱": "脫",
        "键": "鍵",
        "欧": "歐",
        "剑": "劍",
        "冲": "衝",
        "锋": "鋒",
        "减": "減",
        "状": "狀",
        "态": "態",
        "说": "說",
        "选": "選",
        "单": "單",
        "双": "雙",
        "只": "隻",
        "场": "場",
        "们": "們",
        "胜": "勝",
        "败": "敗",
        "结": "結",
        "实": "實",
        "王": "壬",  # frequent OCR confusion for 西獅海壬 -> 西狮海王
        "靳": "斬",  # frequent OCR confusion for 貓鼬斬 -> 猫鼬靳
        "隆": "陸",  # frequent OCR confusion for 烈咬陸鯊 -> 烈咬隆藏
        "藏": "鯊",
        "屋": "陸",
        "胶": "咬",
        "陵": "陸",
        "驾": "鱷",  # frequent OCR confusion for 骨紋巨聲鱷 -> 骨紋巨駕/登
        "登": "鱷",
        "智": "鱷",
        "擎": "擊",  # 擊掌奇襲 -> 擎掌奇裝/挚掌奇膜
        "挚": "擊",
        "装": "襲",
        "膜": "襲",
        "戴": "戰",
        "巢": "果",
        "听": "斬",
        "断": "斬",
    }
)


def normalize_ocr_text(text: str) -> str:
    """Normalize whitespace and frequent Traditional/Simplified OCR confusions."""
    cleaned = re.sub(r"[\s·•・`~_|]+", "", text or "")
    # Note: str.maketrans only accepts single-char keys; apply multi-char OCR fixes first
    cleaned = cleaned.replace("威泰", "威嚇")
    return cleaned.translate(_OCR_CHAR_NORM)


SUPPORTED_LANGS: tuple[str, ...] = ("zh-Hant", "zh-Hans", "en", "ja", "ko")


def _pick_lang(lang: str, zh_hant: str, zh_hans: str, en: str, ja: str, ko: str) -> str:
    if lang == "zh-Hans":
        return zh_hans or zh_hant
    if lang == "en":
        return en or zh_hant
    if lang == "ja":
        return ja or en or zh_hant
    if lang == "ko":
        return ko or en or zh_hant
    return zh_hant


@dataclass(frozen=True)
class PokemonEntry:
    dex_id: int
    form_id: int
    zh_hant: str
    zh_hans: str
    en: str
    types: tuple[str, ...]
    base_stats: dict[str, int]
    ja: str = ""
    ko: str = ""

    @property
    def key(self) -> str:
        return f"{self.dex_id}_{self.form_id}"

    def label(self, lang: str = "zh-Hant") -> str:
        return _pick_lang(lang, self.zh_hant, self.zh_hans, self.en, self.ja, self.ko)


@dataclass(frozen=True)
class MoveEntry:
    id: int
    zh_hant: str
    zh_hans: str
    en: str
    type: str
    category: str
    power: int
    pp: int
    ja: str = ""
    ko: str = ""
    priority: int = 0
    target: str = "single"

    def label(self, lang: str = "zh-Hant") -> str:
        return _pick_lang(lang, self.zh_hant, self.zh_hans, self.en, self.ja, self.ko)


@dataclass(frozen=True)
class NamedIdEntry:
    id: int
    zh_hant: str
    zh_hans: str
    en: str
    ja: str = ""
    ko: str = ""

    def label(self, lang: str = "zh-Hant") -> str:
        return _pick_lang(lang, self.zh_hant, self.zh_hans, self.en, self.ja, self.ko)


@dataclass(frozen=True)
class NatureEntry:
    id: int
    zh_hant: str
    en: str
    plus: str | None
    minus: str | None
    zh_hans: str = ""
    ja: str = ""
    ko: str = ""

    def label(self, lang: str = "zh-Hant") -> str:
        return _pick_lang(lang, self.zh_hant, self.zh_hans or self.zh_hant, self.en, self.ja, self.ko)


class PokedexDB:
    """In-memory Pokédex & competitive glossary with layered base catalog + YAML overrides."""

    def __init__(
        self,
        data_path: Path | None = None,
        catalog_dir: Path | None = None,
        overrides_path: Path | None = None,
    ) -> None:
        raw = self._load_layered_data(data_path, catalog_dir, overrides_path)

        self.pokemon: list[PokemonEntry] = [
            PokemonEntry(
                dex_id=p["dex_id"],
                form_id=p["form_id"],
                zh_hant=p["zh_hant"],
                zh_hans=p.get("zh_hans", p["zh_hant"]),
                en=p["en"],
                ja=p.get("ja", ""),
                ko=p.get("ko", ""),
                types=tuple(p["types"]),
                base_stats=dict(p["base_stats"]),
            )
            for p in raw["pokemon"]
        ]
        self.moves: list[MoveEntry] = [
            MoveEntry(
                id=m["id"],
                zh_hant=m["zh_hant"],
                zh_hans=m.get("zh_hans", m["zh_hant"]),
                en=m["en"],
                ja=m.get("ja", ""),
                ko=m.get("ko", ""),
                type=m["type"],
                category=m["category"],
                power=m["power"],
                pp=m["pp"],
                priority=int(m.get("priority", 0) or 0),
                target=m.get("target", "single") or "single",
            )
            for m in raw["moves"]
        ]
        self.items: list[NamedIdEntry] = [
            NamedIdEntry(
                id=it["id"],
                zh_hant=it["zh_hant"],
                zh_hans=it.get("zh_hans", it["zh_hant"]),
                en=it["en"],
                ja=it.get("ja", ""),
                ko=it.get("ko", ""),
            )
            for it in raw["items"]
        ]
        self.abilities: list[NamedIdEntry] = [
            NamedIdEntry(
                id=ab["id"],
                zh_hant=ab["zh_hant"],
                zh_hans=ab.get("zh_hans", ab["zh_hant"]),
                en=ab["en"],
                ja=ab.get("ja", ""),
                ko=ab.get("ko", ""),
            )
            for ab in raw["abilities"]
        ]
        self.natures: list[NatureEntry] = [
            NatureEntry(
                id=na["id"],
                zh_hant=na["zh_hant"],
                zh_hans=na.get("zh_hans", na["zh_hant"]),
                en=na["en"],
                ja=na.get("ja", ""),
                ko=na.get("ko", ""),
                plus=na.get("plus"),
                minus=na.get("minus"),
            )
            for na in raw["natures"]
        ]
        self.type_names_by_key: dict[str, dict[str, str]] = {
            t["key"]: t for t in (raw.get("types") or [])
        }

        self.pokemon_by_key: dict[str, PokemonEntry] = {p.key: p for p in self.pokemon}
        self.pokemon_by_name: dict[str, PokemonEntry] = {p.zh_hant: p for p in self.pokemon}
        self.move_by_id: dict[int, MoveEntry] = {m.id: m for m in self.moves}
        self.move_by_name: dict[str, MoveEntry] = {m.zh_hant: m for m in self.moves}
        self.item_by_id: dict[int, NamedIdEntry] = {i.id: i for i in self.items}
        self.ability_by_id: dict[int, NamedIdEntry] = {a.id: a for a in self.abilities}
        self.nature_by_id: dict[int, NatureEntry] = {n.id: n for n in self.natures}

        # Precompute normalized lookup tables covering all 5 official languages (zh-Hant, zh-Hans, en, ja, ko)
        def _build_5lang_index(entries):
            idx = []
            for obj in entries:
                seen_norms = set()
                for raw_val in (obj.zh_hant, obj.zh_hans, obj.en, obj.ja, obj.ko):
                    if not raw_val:
                        continue
                    nv = normalize_ocr_text(raw_val).lower()
                    if nv and nv not in seen_norms:
                        seen_norms.add(nv)
                        idx.append((nv, obj))
            return idx

        self._poke_norm = _build_5lang_index(self.pokemon)
        self._move_norm = _build_5lang_index(self.moves)
        self._item_norm = _build_5lang_index(self.items)
        self._ability_norm = _build_5lang_index(self.abilities)

    def type_label(self, type_zh_hant: str, lang: str = "zh-Hant") -> str:
        t = self.type_names_by_key.get(type_zh_hant)
        if not t:
            return type_zh_hant
        return _pick_lang(
            lang,
            t.get("zh_hant", type_zh_hant),
            t.get("zh_hans", type_zh_hant),
            t.get("en", type_zh_hant),
            t.get("ja", type_zh_hant),
            t.get("ko", type_zh_hant),
        )

    def pokemon_label(self, canonical_zh_hant: str, lang: str = "zh-Hant") -> str:
        ent = self.pokemon_by_name.get(canonical_zh_hant)
        return ent.label(lang) if ent else canonical_zh_hant

    def move_label(self, canonical_zh_hant: str, lang: str = "zh-Hant") -> str:
        ent = self.move_by_name.get(canonical_zh_hant)
        return ent.label(lang) if ent else canonical_zh_hant

    def get_nature_by_arrows(self, plus_stat: str | None, minus_stat: str | None) -> NatureEntry | None:
        """Look up NatureEntry from boosted (+) and lowered (-) stat keys ('atk','def','spa','spd','spe')."""
        if plus_stat == minus_stat:
            # Neutral nature (all 5 neutral natures have plus=None, minus=None; return 勤奮/Hardy as canonical neutral)
            for n in self.natures:
                if n.plus is None and n.minus is None:
                    return n
            return None
        for n in self.natures:
            if n.plus == plus_stat and n.minus == minus_stat:
                return n
        return None

    def match_nature(self, raw_name: str, min_score: float = 0.55) -> tuple[NatureEntry | None, float]:
        cleaned = re.sub(r"[！!。，,\s]+$", "", raw_name or "").strip()
        table: list[tuple[str, object]] = []
        for n in self.natures:
            for v in (n.zh_hant, n.zh_hans, n.en, n.ja, n.ko):
                if v:
                    table.append((normalize_ocr_text(v).lower(), n))
        return self._best_match(cleaned, table, min_score=min_score)

    @staticmethod
    def _load_layered_data(
        data_path: Path | None,
        catalog_dir: Path | None,
        overrides_path: Path | None,
    ) -> dict:
        pkg_root = Path(__file__).resolve().parents[3]
        seed_path = data_path or (Path(__file__).resolve().parent.parent / "data" / "pokedex_zh_hant.json")
        cat_dir = catalog_dir or (
            Path.cwd() / "data" / "catalog" if (Path.cwd() / "data" / "catalog" / "pokemon.json").exists()
            else pkg_root / "data" / "catalog"
        )
        ov_path = overrides_path or (
            Path.cwd() / "configs" / "catalog_overrides.yaml" if (Path.cwd() / "configs" / "catalog_overrides.yaml").exists()
            else pkg_root / "configs" / "catalog_overrides.yaml"
        )

        # Layer 1: Split full catalog (data/catalog/*.json) if present, else bundled seed JSON
        if data_path is None and (cat_dir / "pokemon.json").exists():
            raw = {
                "pokemon": json.loads((cat_dir / "pokemon.json").read_text(encoding="utf-8")),
                "moves": json.loads((cat_dir / "moves.json").read_text(encoding="utf-8")),
                "items": json.loads((cat_dir / "items.json").read_text(encoding="utf-8")),
                "abilities": json.loads((cat_dir / "abilities.json").read_text(encoding="utf-8")),
                "natures": json.loads((cat_dir / "natures.json").read_text(encoding="utf-8")),
                "types": json.loads((cat_dir / "types.json").read_text(encoding="utf-8"))
                if (cat_dir / "types.json").exists()
                else [],
            }
        else:
            raw = json.loads(seed_path.read_text(encoding="utf-8"))

        # Layer 2: Merge configs/catalog_overrides.yaml (Champions exclusives & balance patches)
        if ov_path.exists():
            overrides = yaml.safe_load(ov_path.read_text(encoding="utf-8")) or {}
            poke_map = {(p["dex_id"], p["form_id"]): p for p in raw["pokemon"]}
            for p in overrides.get("pokemon") or []:
                poke_map[(p["dex_id"], p["form_id"])] = p
            raw["pokemon"] = list(poke_map.values())

            for section in ("moves", "items", "abilities"):
                sec_map = {x["id"]: x for x in raw[section]}
                for item in overrides.get(section) or []:
                    sec_map[item["id"]] = item
                raw[section] = list(sec_map.values())

        return raw

    @staticmethod
    def _best_match(query: str, table: list[tuple[str, object]], min_score: float = 0.56):
        q = normalize_ocr_text(query).lower()
        if not q:
            return None, 0.0
        best_item = None
        best_score = 0.0
        q_mega = ("超級" in q) or ("mega" in q) or ("メガ" in q) or ("메가" in q)
        for target_norm, obj in table:
            if q == target_norm:
                return obj, 1.0
            # Substring bonus for partially truncated OCR (e.g. "焰咆哮虎", "力量石")
            seq = SequenceMatcher(None, q, target_norm).ratio()
            overlap = len(set(q) & set(target_norm)) / max(len(set(target_norm)), 1)
            if len(q) >= 2 and q in target_norm:
                score = max(seq, 0.72 + 0.25 * (len(q) / len(target_norm)))
            else:
                score = 0.65 * seq + 0.35 * overlap
            # Penalize Mega prefix mismatch across all 5 languages
            t_mega = ("超級" in target_norm) or ("mega" in target_norm) or ("メガ" in target_norm) or ("메가" in target_norm)
            if q_mega != t_mega:
                score -= 0.25
            if score > best_score:
                best_score = score
                best_item = obj
        if best_score >= min_score:
            return best_item, best_score
        return None, best_score

    def match_pokemon(self, raw_name: str, min_score: float = 0.52) -> tuple[PokemonEntry | None, float]:
        """Fuzzy-match OCR text (zh-Hant / zh-Hans / en / ja / ko) to canonical PokemonEntry."""
        cleaned = re.sub(
            r"^(?:對手的|对手的|我方的|上吧[！!]?|The opposing\s+|相手の|상대\s+)",
            "",
            raw_name or "",
            flags=re.IGNORECASE,
        ).strip()
        cleaned = re.sub(r"[！!。，,\s]+$", "", cleaned)
        return self._best_match(cleaned, self._poke_norm, min_score=min_score)

    def match_move(self, raw_name: str, min_score: float = 0.55) -> tuple[MoveEntry | None, float]:
        cleaned = re.sub(r"[！!。，,\s]+$", "", raw_name or "").strip()
        return self._best_match(cleaned, self._move_norm, min_score=min_score)

    def match_item(self, raw_name: str, min_score: float = 0.55) -> tuple[NamedIdEntry | None, float]:
        cleaned = re.sub(r"[！!。，,\s]+$", "", raw_name or "").strip()
        return self._best_match(cleaned, self._item_norm, min_score=min_score)

    def match_ability(self, raw_name: str, min_score: float = 0.55) -> tuple[NamedIdEntry | None, float]:
        cleaned = re.sub(r"[！!。，,\s]+$", "", raw_name or "").strip()
        return self._best_match(cleaned, self._ability_norm, min_score=min_score)


_DEFAULT_DB: PokedexDB | None = None


def get_pokedex_db() -> PokedexDB:
    global _DEFAULT_DB
    if _DEFAULT_DB is None:
        _DEFAULT_DB = PokedexDB()
    return _DEFAULT_DB
