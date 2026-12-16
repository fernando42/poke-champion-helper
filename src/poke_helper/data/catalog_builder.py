"""Structured Pokédex / Moves / Items / Abilities / Natures catalog builder from public PokeAPI CSVs."""

from __future__ import annotations

import csv
import io
import json
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CDN_BASE = "https://cdn.jsdelivr.net/gh/PokeAPI/pokeapi@master/data/v2/csv"
GITHUB_BASE = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv"

# PokeAPI language IDs: 3 = ko, 4 = zh-Hant, 9 = en, 11 = ja, 12 = zh-Hans
LANG_KO = 3
LANG_ZH_HANT = 4
LANG_EN = 9
LANG_JA = 11
LANG_ZH_HANS = 12
SUPPORTED_LANG_IDS = (LANG_KO, LANG_ZH_HANT, LANG_EN, LANG_JA, LANG_ZH_HANS)

# PokeAPI type_id -> Traditional Chinese type name
TYPE_ID_ZH_HANT: dict[int, str] = {
    1: "一般",
    2: "格鬥",
    3: "飛行",
    4: "毒",
    5: "地面",
    6: "岩石",
    7: "蟲",
    8: "幽靈",
    9: "鋼",
    10: "火",
    11: "水",
    12: "草",
    13: "電",
    14: "超能力",
    15: "冰",
    16: "龍",
    17: "惡",
    18: "妖精",
}

DAMAGE_CLASS_MAP: dict[int, str] = {
    1: "status",
    2: "physical",
    3: "special",
}

STAT_ID_MAP: dict[int, str] = {
    1: "hp",
    2: "atk",
    3: "def",
    4: "spa",
    5: "spd",
    6: "spe",
}

MOVE_TARGET_MAP: dict[int, str] = {
    3: "ally",
    4: "users_field",
    6: "opponents_field",
    7: "user",
    9: "all_other_pokemon",
    10: "single",
    11: "all_opponents",
    12: "entire_field",
    13: "user_and_allies",
    14: "all_pokemon",
}

NATURES_STATIC: list[dict[str, Any]] = [
    {"id": 0, "zh_hant": "勤奮", "zh_hans": "勤奋", "en": "Hardy", "ja": "がんばりや", "ko": "노력", "plus": None, "minus": None},
    {"id": 1, "zh_hant": "怕寂寞", "zh_hans": "怕寂寞", "en": "Lonely", "ja": "さみしがり", "ko": "외로움", "plus": "atk", "minus": "def"},
    {"id": 2, "zh_hant": "勇敢", "zh_hans": "勇敢", "en": "Brave", "ja": "ゆうかん", "ko": "용감", "plus": "atk", "minus": "spe"},
    {"id": 3, "zh_hant": "固執", "zh_hans": "固执", "en": "Adamant", "ja": "いじっぱり", "ko": "고집", "plus": "atk", "minus": "spa"},
    {"id": 4, "zh_hant": "頑皮", "zh_hans": "顽皮", "en": "Naughty", "ja": "やんちゃ", "ko": "개구쟁이", "plus": "atk", "minus": "spd"},
    {"id": 5, "zh_hant": "大膽", "zh_hans": "大胆", "en": "Bold", "ja": "ずぶとい", "ko": "대담", "plus": "def", "minus": "atk"},
    {"id": 6, "zh_hant": "坦率", "zh_hans": "坦率", "en": "Docile", "ja": "すなお", "ko": "온순", "plus": None, "minus": None},
    {"id": 7, "zh_hant": "悠閒", "zh_hans": "悠闲", "en": "Relaxed", "ja": "のんき", "ko": "무사태평", "plus": "def", "minus": "spe"},
    {"id": 8, "zh_hant": "淘氣", "zh_hans": "淘气", "en": "Impish", "ja": "わんぱく", "ko": "장난꾸러기", "plus": "def", "minus": "spa"},
    {"id": 9, "zh_hant": "樂天", "zh_hans": "乐天", "en": "Lax", "ja": "のうてんき", "ko": "촐랑", "plus": "def", "minus": "spd"},
    {"id": 10, "zh_hant": "膽小", "zh_hans": "胆小", "en": "Timid", "ja": "おくびょう", "ko": "겁쟁이", "plus": "spe", "minus": "atk"},
    {"id": 11, "zh_hant": "急躁", "zh_hans": "急躁", "en": "Hasty", "ja": "せっかち", "ko": "성급", "plus": "spe", "minus": "def"},
    {"id": 12, "zh_hant": "認真", "zh_hans": "认真", "en": "Serious", "ja": "まじめ", "ko": "성실", "plus": None, "minus": None},
    {"id": 13, "zh_hant": "爽朗", "zh_hans": "爽朗", "en": "Jolly", "ja": "ようき", "ko": "명랑", "plus": "spe", "minus": "spa"},
    {"id": 14, "zh_hant": "天真", "zh_hans": "天真", "en": "Naive", "ja": "むじゃき", "ko": "천진난만", "plus": "spe", "minus": "spd"},
    {"id": 15, "zh_hant": "內斂", "zh_hans": "内敛", "en": "Modest", "ja": "ひかえめ", "ko": "조심", "plus": "spa", "minus": "atk"},
    {"id": 16, "zh_hant": "慢吞吞", "zh_hans": "慢吞吞", "en": "Mild", "ja": "おっとり", "ko": "의젓", "plus": "spa", "minus": "def"},
    {"id": 17, "zh_hant": "冷靜", "zh_hans": "冷静", "en": "Quiet", "ja": "れいせい", "ko": "냉정", "plus": "spa", "minus": "spe"},
    {"id": 18, "zh_hant": "害羞", "zh_hans": "害羞", "en": "Bashful", "ja": "てれや", "ko": "수줍음", "plus": None, "minus": None},
    {"id": 19, "zh_hant": "馬虎", "zh_hans": "马虎", "en": "Rash", "ja": "うっかりや", "ko": "덜렁", "plus": "spa", "minus": "spd"},
    {"id": 20, "zh_hant": "溫和", "zh_hans": "温和", "en": "Calm", "ja": "おだやか", "ko": "차분", "plus": "spd", "minus": "atk"},
    {"id": 21, "zh_hant": "溫順", "zh_hans": "温顺", "en": "Gentle", "ja": "おとなしい", "ko": "얌전", "plus": "spd", "minus": "def"},
    {"id": 22, "zh_hant": "自大", "zh_hans": "自大", "en": "Sassy", "ja": "なまいき", "ko": "건방", "plus": "spd", "minus": "spe"},
    {"id": 23, "zh_hant": "慎重", "zh_hans": "慎重", "en": "Careful", "ja": "しんちょう", "ko": "신중", "plus": "spd", "minus": "spa"},
    {"id": 24, "zh_hant": "浮躁", "zh_hans": "浮躁", "en": "Quirky", "ja": "きまぐれ", "ko": "변덕", "plus": None, "minus": None},
]


def _fetch_csv(filename: str, timeout: int = 20) -> list[dict[str, str]]:
    last_err: Exception | None = None
    for base in (CDN_BASE, GITHUB_BASE):
        url = f"{base}/{filename}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "poke-champion-helper/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8")
            return list(csv.DictReader(io.StringIO(text)))
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {filename}: {last_err}")


def _index_names(rows: list[dict[str, str]], id_col: str) -> dict[int, dict[int, str]]:
    out: dict[int, dict[int, str]] = defaultdict(dict)
    for r in rows:
        lid = int(r["local_language_id"])
        if lid in SUPPORTED_LANG_IDS:
            out[int(r[id_col])][lid] = r["name"].strip()
    return out


def build_structured_catalog(
    output_dir: str | Path = "data/catalog",
    game_version: dict[str, str] | None = None,
) -> dict[str, int]:
    """Download public PokeAPI CSV tables and write clean split JSON files under output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Pokémon (species + alternate / Mega / regional forms)
    pokemon_rows = _fetch_csv("pokemon.csv")
    species_names = _index_names(_fetch_csv("pokemon_species_names.csv"), "pokemon_species_id")
    forms_rows = _fetch_csv("pokemon_forms.csv")
    form_names_raw = _fetch_csv("pokemon_form_names.csv")
    stats_rows = _fetch_csv("pokemon_stats.csv")
    types_rows = _fetch_csv("pokemon_types.csv")

    stats_by_pid: dict[int, dict[str, int]] = defaultdict(dict)
    for r in stats_rows:
        st_name = STAT_ID_MAP.get(int(r["stat_id"]))
        if st_name:
            stats_by_pid[int(r["pokemon_id"])][st_name] = int(r["base_stat"])

    types_by_pid: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for r in types_rows:
        tname = TYPE_ID_ZH_HANT.get(int(r["type_id"]))
        if tname:
            types_by_pid[int(r["pokemon_id"])].append((int(r["slot"]), tname))

    form_id_by_pid: dict[int, int] = {}
    form_order_by_pid: dict[int, int] = {}
    for r in forms_rows:
        pid = int(r["pokemon_id"])
        if pid not in form_id_by_pid:
            form_id_by_pid[pid] = int(r["id"])
            form_order_by_pid[pid] = max(0, int(r["form_order"]) - 1)

    form_names_by_fid: dict[int, dict[int, str]] = defaultdict(dict)
    for r in form_names_raw:
        lid = int(r["local_language_id"])
        if lid in SUPPORTED_LANG_IDS:
            pname = (r.get("pokemon_name") or "").strip()
            if pname:
                form_names_by_fid[int(r["pokemon_form_id"])][lid] = pname

    pokemon_out: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, int]] = set()
    form_counters: dict[int, int] = defaultdict(int)

    for r in pokemon_rows:
        pid = int(r["id"])
        dex_id = int(r["species_id"])
        ident = r["identifier"]
        # Skip Gigantamax / Totem / cosmetic battle-only clutter that doesn't appear in Champions
        if any(skip in ident for skip in ("-gmax", "-totem", "-starter", "-busted", "-cap")):
            continue
        is_default = r["is_default"] == "1"
        if is_default:
            form_idx = 0
        else:
            form_counters[dex_id] += 1
            form_idx = form_counters[dex_id]
        if (dex_id, form_idx) in seen_keys:
            continue
        seen_keys.add((dex_id, form_idx))

        fid = form_id_by_pid.get(pid)
        fnames = form_names_by_fid.get(fid, {}) if fid else {}
        snames = species_names.get(dex_id, {})

        zh_hant = fnames.get(LANG_ZH_HANT) or snames.get(LANG_ZH_HANT) or ident
        zh_hans = fnames.get(LANG_ZH_HANS) or snames.get(LANG_ZH_HANS) or zh_hant
        en = fnames.get(LANG_EN) or snames.get(LANG_EN) or ident
        ja = fnames.get(LANG_JA) or snames.get(LANG_JA) or en
        ko = fnames.get(LANG_KO) or snames.get(LANG_KO) or en

        # Clean Mega prefix across all 5 languages if PokeAPI lacked a form name
        if "-mega" in ident:
            suffix = "X" if ident.endswith("-mega-x") else ("Y" if ident.endswith("-mega-y") else "")
            if "超級" not in zh_hant and snames.get(LANG_ZH_HANT):
                zh_hant = f"超級{snames[LANG_ZH_HANT]}{suffix}"
            if "超级" not in zh_hans and snames.get(LANG_ZH_HANS):
                zh_hans = f"超级{snames[LANG_ZH_HANS]}{suffix}"
            if "メガ" not in ja and snames.get(LANG_JA):
                ja = f"メガ{snames[LANG_JA]}{suffix}"
            if "메가" not in ko and snames.get(LANG_KO):
                ko = f"메가{snames[LANG_KO]}{suffix}"

        t_list = [t for _, t in sorted(types_by_pid.get(pid, []))]
        b_stats = stats_by_pid.get(pid, {})
        if len(b_stats) < 6 or not t_list:
            continue

        pokemon_out.append(
            {
                "dex_id": dex_id,
                "form_id": form_idx,
                "zh_hant": zh_hant,
                "zh_hans": zh_hans,
                "en": en,
                "ja": ja,
                "ko": ko,
                "types": t_list,
                "base_stats": b_stats,
            }
        )

    # 2. Moves
    move_rows = _fetch_csv("moves.csv")
    move_names = _index_names(_fetch_csv("move_names.csv"), "move_id")
    moves_out: list[dict[str, Any]] = []
    for r in move_rows:
        mid = int(r["id"])
        if mid >= 10000:
            continue  # Skip shadow / non-standard moves
        mtype = TYPE_ID_ZH_HANT.get(int(r["type_id"]), "一般")
        cat = DAMAGE_CLASS_MAP.get(int(r["damage_class_id"]), "status")
        power = int(r["power"]) if r.get("power") else 0
        accuracy = int(r["accuracy"]) if r.get("accuracy") else None
        pp = int(r["pp"]) if r.get("pp") else 5
        priority = int(r["priority"]) if r.get("priority") else 0
        target = MOVE_TARGET_MAP.get(int(r["target_id"]) if r.get("target_id") else 10, "single")
        names = move_names.get(mid, {})
        zh_hant = names.get(LANG_ZH_HANT) or names.get(LANG_EN) or r["identifier"]
        zh_hans = names.get(LANG_ZH_HANS) or zh_hant
        en = names.get(LANG_EN) or r["identifier"]
        ja = names.get(LANG_JA) or en
        ko = names.get(LANG_KO) or en
        moves_out.append(
            {
                "id": mid,
                "zh_hant": zh_hant,
                "zh_hans": zh_hans,
                "en": en,
                "ja": ja,
                "ko": ko,
                "type": mtype,
                "category": cat,
                "power": power,
                "accuracy": accuracy,
                "pp": pp,
                "priority": priority,
                "target": target,
            }
        )

    # 3. Abilities
    ab_rows = _fetch_csv("abilities.csv")
    ab_names = _index_names(_fetch_csv("ability_names.csv"), "ability_id")
    abilities_out: list[dict[str, Any]] = []
    for r in ab_rows:
        aid = int(r["id"])
        if aid >= 10000:
            continue
        names = ab_names.get(aid, {})
        zh_hant = names.get(LANG_ZH_HANT) or names.get(LANG_EN) or r["identifier"]
        zh_hans = names.get(LANG_ZH_HANS) or zh_hant
        en = names.get(LANG_EN) or r["identifier"]
        ja = names.get(LANG_JA) or en
        ko = names.get(LANG_KO) or en
        abilities_out.append({"id": aid, "zh_hant": zh_hant, "zh_hans": zh_hans, "en": en, "ja": ja, "ko": ko})

    # 4. Items (mapped to official in-game item index matching pdetail-*.json!)
    item_rows = _fetch_csv("items.csv")
    item_names = _index_names(_fetch_csv("item_names.csv"), "item_id")
    item_gi_rows = _fetch_csv("item_game_indices.csv")
    # Pick highest generation game_index per PokeAPI item_id
    best_gi: dict[int, tuple[int, int]] = {}
    for r in item_gi_rows:
        iid = int(r["item_id"])
        gen = int(r["generation_id"])
        gidx = int(r["game_index"])
        if iid not in best_gi or gen > best_gi[iid][0]:
            best_gi[iid] = (gen, gidx)

    items_by_game_id: dict[int, dict[str, Any]] = {}
    for r in item_rows:
        pokeapi_id = int(r["id"])
        game_id = best_gi[pokeapi_id][1] if pokeapi_id in best_gi else pokeapi_id
        names = item_names.get(pokeapi_id, {})
        zh_hant = names.get(LANG_ZH_HANT) or names.get(LANG_EN) or r["identifier"]
        zh_hans = names.get(LANG_ZH_HANS) or zh_hant
        en = names.get(LANG_EN) or r["identifier"]
        ja = names.get(LANG_JA) or en
        ko = names.get(LANG_KO) or en
        # Prefer entries that have Traditional Chinese name if game_id collides
        if game_id not in items_by_game_id or LANG_ZH_HANT in names:
            items_by_game_id[game_id] = {
                "id": game_id,
                "zh_hant": zh_hant,
                "zh_hans": zh_hans,
                "en": en,
                "ja": ja,
                "ko": ko,
            }
    items_out = [items_by_game_id[k] for k in sorted(items_by_game_id)]

    # 5. Official 25 Natures & 18 Types directly from PokeAPI official game strings
    nature_rows = _fetch_csv("natures.csv")
    nature_names = _index_names(_fetch_csv("nature_names.csv"), "nature_id")
    stat_lookup = {1: "hp", 2: "atk", 3: "def", 4: "spa", 5: "spd", 6: "spe"}
    # Build official nature list indexed by Gen 3-9 internal game_index (0..24) matching pdetail seim
    natures_by_gi: dict[int, dict[str, Any]] = {}
    for r in nature_rows:
        nid = int(r["id"])
        gi = int(r["game_index"])
        dec = int(r["decreased_stat_id"])
        inc = int(r["increased_stat_id"])
        names = nature_names.get(nid, {})
        natures_by_gi[gi] = {
            "id": gi,
            "zh_hant": names.get(LANG_ZH_HANT) or NATURES_STATIC[gi]["zh_hant"],
            "zh_hans": names.get(LANG_ZH_HANS) or NATURES_STATIC[gi]["zh_hans"],
            "en": names.get(LANG_EN) or NATURES_STATIC[gi]["en"],
            "ja": names.get(LANG_JA) or NATURES_STATIC[gi]["ja"],
            "ko": names.get(LANG_KO) or NATURES_STATIC[gi]["ko"],
            "plus": None if inc == dec else stat_lookup.get(inc),
            "minus": None if inc == dec else stat_lookup.get(dec),
        }
    natures_out = [natures_by_gi[k] for k in sorted(natures_by_gi)]

    type_names = _index_names(_fetch_csv("type_names.csv"), "type_id")
    types_out: list[dict[str, Any]] = []
    for tid, zh_hant_key in sorted(TYPE_ID_ZH_HANT.items()):
        tn = type_names.get(tid, {})
        types_out.append(
            {
                "id": tid,
                "key": zh_hant_key,
                "zh_hant": tn.get(LANG_ZH_HANT, zh_hant_key),
                "zh_hans": tn.get(LANG_ZH_HANS, zh_hant_key),
                "en": tn.get(LANG_EN, zh_hant_key),
                "ja": tn.get(LANG_JA, zh_hant_key),
                "ko": tn.get(LANG_KO, zh_hant_key),
            }
        )

    # Write split structured tables
    (out / "pokemon.json").write_text(json.dumps(pokemon_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "moves.json").write_text(json.dumps(moves_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "abilities.json").write_text(json.dumps(abilities_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "items.json").write_text(json.dumps(items_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "natures.json").write_text(json.dumps(natures_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "types.json").write_text(json.dumps(types_out, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = {
        "pokemon": len(pokemon_out),
        "moves": len(moves_out),
        "abilities": len(abilities_out),
        "items": len(items_out),
        "natures": len(natures_out),
        "types": len(types_out),
    }
    meta = {
        "schema_version": 1,
        "source": "PokeAPI/pokeapi (data/v2/csv)",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "game_version": game_version,
        "counts": counts,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return counts


def read_catalog_meta(catalog_dir: str | Path = "data/catalog") -> dict[str, Any]:
    p = Path(catalog_dir) / "meta.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def save_catalog_game_version(game_version: dict[str, str], catalog_dir: str | Path = "data/catalog") -> dict[str, Any]:
    p = Path(catalog_dir) / "meta.json"
    meta = read_catalog_meta(catalog_dir)
    meta["game_version"] = game_version
    meta["version_checked_at"] = datetime.now(timezone.utc).isoformat()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
