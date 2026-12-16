"""OCR importer for Pokémon Champions 2-page 3x2 Team Summary screens (能力 & 狀態 tabs) and in-battle Status Modal."""

from __future__ import annotations

import re
from typing import Literal

import cv2
import numpy as np

from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db
from poke_helper.assistant.speed_calc import calc_champions_stat
from poke_helper.state.team_store import StatBlock, UserPokemonBuild, UserTeam, canonicalize_team
from poke_helper.vision.ocr_engine import OcrEngine
from poke_helper.vision.roi import crop_norm

# Verified normalized 3x2 card grid coordinates on 20:9 Pokémon Champions "對戰隊伍" screen
_COL_X: tuple[tuple[float, float], ...] = ((0.175, 0.490), (0.510, 0.825))
_ROW_Y: tuple[tuple[float, float], ...] = ((0.238, 0.422), (0.440, 0.624), (0.642, 0.826))

TEAM_CARD_BOXES: list[tuple[int, tuple[float, float, float, float]]] = [
    (row_i * 2 + col_i + 1, (cx1, cy1, cx2, cy2))
    for row_i, (cy1, cy2) in enumerate(_ROW_Y)
    for col_i, (cx1, cx2) in enumerate(_COL_X)
]


def _lime_ratio(bgr: np.ndarray) -> float:
    if bgr is None or bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (24, 110, 150), (55, 255, 255))
    return float((mask > 0).mean())


def detect_team_sheet_tab(frame_bgr: np.ndarray) -> Literal["abilities_moves", "stats", "unknown"]:
    """Detect whether screenshot shows the 能力 (abilities & moves) or 狀態 (stats & nature arrows) tab."""
    if frame_bgr is None or frame_bgr.size == 0:
        return "unknown"
    left_tab = crop_norm(frame_bgr, (0.35, 0.170, 0.50, 0.225))
    right_tab = crop_norm(frame_bgr, (0.50, 0.170, 0.65, 0.225))
    l_lime = _lime_ratio(left_tab)
    r_lime = _lime_ratio(right_tab)
    if l_lime > 0.25 and l_lime > r_lime + 0.15:
        return "abilities_moves"
    if r_lime > 0.25 and r_lime > l_lime + 0.15:
        return "stats"
    return "unknown"


def _read_clean(ocr: OcrEngine, patch_bgr: np.ndarray, scale: float = 2.0, min_conf: float = 0.35) -> str:
    if patch_bgr is None or patch_bgr.size == 0:
        return ""
    up = cv2.resize(patch_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else patch_bgr
    padded = cv2.copyMakeBorder(up, 12, 12, 16, 16, cv2.BORDER_REPLICATE)
    lines, _ = ocr.read_lines(padded, upscale_if_narrow=0, min_confidence=min_conf)
    return " ".join(ln.text for ln in lines).strip()


def _detect_nature_arrows_from_card(card_bgr: np.ndarray) -> tuple[str | None, str | None]:
    """Detect pink up-arrow (boosted stat) and cyan down-arrow (lowered stat) on the 狀態 card."""
    row_bands = ((0.29, 0.51), (0.52, 0.75), (0.76, 0.97))
    # (stat_key, row_idx, arrow_x_range) — arrows sit immediately after the 2-char stat label
    stat_arrow_boxes = [
        ("atk", 1, (0.145, 0.225)),
        ("def", 2, (0.145, 0.225)),
        ("spa", 0, (0.635, 0.715)),
        ("spd", 1, (0.635, 0.715)),
        ("spe", 2, (0.635, 0.715)),
    ]
    plus_stat: str | None = None
    minus_stat: str | None = None
    best_pink = 0.012
    best_cyan = 0.012

    for stat_key, r_idx, (ax1, ax2) in stat_arrow_boxes:
        ay1, ay2 = row_bands[r_idx]
        patch = crop_norm(card_bgr, (ax1, ay1, ax2, ay2))
        if patch.size == 0:
            continue
        b = patch[:, :, 0].astype(np.int16)
        g = patch[:, :, 1].astype(np.int16)
        r = patch[:, :, 2].astype(np.int16)
        # Pink/magenta up-arrow: strong red, low green
        pink_ratio = float(((r > 170) & (r - g > 40)).mean())
        # Cyan/teal down-arrow: strong green+blue, low red
        cyan_ratio = float(((g > 150) & (b > 160) & (g - r > 28) & (b - r > 32)).mean())
        if pink_ratio > best_pink:
            best_pink = pink_ratio
            plus_stat = stat_key
        if cyan_ratio > best_cyan:
            best_cyan = cyan_ratio
            minus_stat = stat_key

    return plus_stat, minus_stat


def parse_abilities_moves_page(
    frame_bgr: np.ndarray,
    ocr: OcrEngine,
    db: PokedexDB | None = None,
) -> list[UserPokemonBuild]:
    """Parse all 6 Pokémon (species, ability, item, 4 moves) from the Team Summary 能力 tab."""
    db = db or get_pokedex_db()
    members: list[UserPokemonBuild] = []

    for slot_num, card_box in TEAM_CARD_BOXES:
        card = crop_norm(frame_bgr, card_box)

        # Read entire left half in 1 OCR call -> lines cleanly separate by y_center:
        # species (~0.14), ability (~0.39), item (~0.64)
        left = crop_norm(card, (0.04, 0.02, 0.52, 0.98))
        left_up = cv2.copyMakeBorder(
            cv2.resize(left, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC),
            12, 12, 16, 16, cv2.BORDER_REPLICATE,
        )
        left_lines, _ = ocr.read_lines(left_up, upscale_if_narrow=0, min_confidence=0.25)

        raw_species = " ".join(ln.text for ln in left_lines if ln.y_center < 0.27).strip()
        if not raw_species:
            continue
        p_ent, score = db.match_pokemon(raw_species, min_score=0.48)
        if not p_ent and score < 0.35:
            continue

        raw_ability = " ".join(ln.text for ln in left_lines if 0.27 <= ln.y_center < 0.51).strip()
        raw_item = " ".join(ln.text for ln in left_lines if ln.y_center >= 0.51).strip()

        ab_ent, _ = db.match_ability(raw_ability, min_score=0.48) if raw_ability else (None, 0.0)
        it_ent, _ = db.match_item(raw_item, min_score=0.52) if raw_item else (None, 0.0)

        # Read entire right half (4 moves) in 1 OCR call
        right = crop_norm(card, (0.55, 0.02, 0.96, 0.98))
        right_up = cv2.copyMakeBorder(
            cv2.resize(right, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC),
            12, 12, 16, 16, cv2.BORDER_REPLICATE,
        )
        right_lines, _ = ocr.read_lines(right_up, upscale_if_narrow=0, min_confidence=0.25)

        moves: list[str] = []
        for ln in right_lines[:4]:
            mv_ent, _ = db.match_move(ln.text, min_score=0.52)
            moves.append(mv_ent.zh_hant if mv_ent else ln.text)

        members.append(
            UserPokemonBuild(
                slot=slot_num,
                species=p_ent.zh_hant if p_ent else raw_species,
                dex_id=p_ent.dex_id if p_ent else None,
                form_id=p_ent.form_id if p_ent else 0,
                ability=ab_ent.zh_hant if ab_ent else (raw_ability or None),
                item=it_ent.zh_hant if it_ent else (raw_item or None),
                moves=moves[:4],
            )
        )
    return members


def parse_stats_page(
    frame_bgr: np.ndarray,
    ocr: OcrEngine,
    db: PokedexDB | None = None,
) -> list[UserPokemonBuild]:
    """Parse all 6 Pokémon (species, Lv50 exact stats, 0-32 SP, and arrow-derived Nature) from the 狀態 tab."""
    db = db or get_pokedex_db()
    members: list[UserPokemonBuild] = []
    row_bands = ((0.29, 0.51), (0.52, 0.75), (0.76, 0.97))
    stat_cells = [
        ("hp", 0, (0.24, 0.50)),
        ("atk", 1, (0.24, 0.50)),
        ("def", 2, (0.24, 0.50)),
        ("spa", 0, (0.73, 0.98)),
        ("spd", 1, (0.73, 0.98)),
        ("spe", 2, (0.73, 0.98)),
    ]

    for slot_num, card_box in TEAM_CARD_BOXES:
        card = crop_norm(frame_bgr, card_box)
        raw_species = _read_clean(ocr, crop_norm(card, (0.11, 0.02, 0.43, 0.27)), scale=2.0)
        if not raw_species:
            continue
        p_ent, _ = db.match_pokemon(raw_species, min_score=0.48)

        stats_blk = StatBlock()
        sp_blk = StatBlock()

        for stat_key, r_idx, (sx1, sx2) in stat_cells:
            sy1, sy2 = row_bands[r_idx]
            row_txt = _read_clean(ocr, crop_norm(card, (sx1, sy1, sx2, sy2)), scale=2.4, min_conf=0.20)
            nums = [int(x) for x in re.findall(r"\d+", row_txt)]
            # First large integer (>= 35) is the Lv50 stat; second integer (0..32) is SP
            stat_val = next((n for n in nums if n >= 35), None)
            if stat_val is not None:
                stats_blk.set(stat_key, stat_val)
            if len(nums) >= 2 and 0 <= nums[-1] <= 32:
                sp_blk.set(stat_key, nums[-1])
            elif stat_val is not None:
                # Re-read just the rightmost SP badge sub-box in case the bar broke OCR line detection
                sp_txt = _read_clean(ocr, crop_norm(card, (sx1 + (sx2 - sx1) * 0.62, sy1, sx2, sy2)), scale=2.6, min_conf=0.18)
                sp_nums = [int(x) for x in re.findall(r"\d+", sp_txt)]
                if sp_nums and 0 <= sp_nums[-1] <= 32:
                    sp_blk.set(stat_key, sp_nums[-1])

        plus_stat, minus_stat = _detect_nature_arrows_from_card(card)
        # Mathematical cross-check against Champions formula
        if p_ent is not None:
            for k in ("atk", "def", "spa", "spd", "spe"):
                s_val = stats_blk.get(k)
                sp_val = sp_blk.get(k)
                if s_val is not None and sp_val is not None:
                    base = p_ent.base_stats[k]
                    if s_val == calc_champions_stat(base, sp_val, 1.1) and s_val != calc_champions_stat(base, sp_val, 1.0):
                        plus_stat = k
                    elif s_val == calc_champions_stat(base, sp_val, 0.9) and s_val != calc_champions_stat(base, sp_val, 1.0):
                        minus_stat = k

        nat_entry = db.get_nature_by_arrows(plus_stat, minus_stat)
        # Back-fill any missed SP value directly from exact Lv50 stat + Nature!
        if p_ent is not None:
            for k in ("hp", "atk", "def", "spa", "spd", "spe"):
                if sp_blk.get(k) is None and stats_blk.get(k) is not None:
                    s_val = stats_blk.get(k)
                    base = p_ent.base_stats[k]
                    if k == "hp":
                        derived = s_val - base - 75
                        if 0 <= derived <= 32:
                            sp_blk.set(k, derived)
                    else:
                        mult = 1.1 if k == plus_stat else (0.9 if k == minus_stat else 1.0)
                        for cand in range(33):
                            if calc_champions_stat(base, cand, mult) == s_val:
                                sp_blk.set(k, cand)
                                break

        members.append(
            UserPokemonBuild(
                slot=slot_num,
                species=p_ent.zh_hant if p_ent else raw_species,
                dex_id=p_ent.dex_id if p_ent else None,
                form_id=p_ent.form_id if p_ent else 0,
                nature=nat_entry.zh_hant if nat_entry else None,
                stats=stats_blk,
                sp_spread=sp_blk,
            )
        )
    return members


def merge_team_pages(
    base_team: UserTeam | None,
    incoming: list[UserPokemonBuild],
    page_type: Literal["abilities_moves", "stats"],
    team_name: str = "識圖錄入隊伍",
    battle_format: Literal["singles", "doubles"] = "doubles",
    db: PokedexDB | None = None,
) -> UserTeam:
    """Merge 能力 and 狀態 parsed members into a single UserTeam without clobbering existing fields."""
    db = db or get_pokedex_db()
    team = base_team.model_copy(deep=True) if base_team else UserTeam(name=team_name, format=battle_format)
    by_slot = {m.slot: m for m in team.members}

    for inc in incoming:
        cur = by_slot.get(inc.slot)
        if cur is None:
            # Also try matching by species if slots shifted
            cur = next((m for m in team.members if m.species == inc.species), None)
        if cur is None:
            by_slot[inc.slot] = inc
        else:
            if inc.species:
                cur.species = inc.species
            if inc.dex_id is not None:
                cur.dex_id = inc.dex_id
                cur.form_id = inc.form_id
            if page_type == "abilities_moves":
                if inc.ability:
                    cur.ability = inc.ability
                if inc.item:
                    cur.item = inc.item
                if inc.moves:
                    cur.moves = inc.moves
            elif page_type == "stats":
                if inc.nature:
                    cur.nature = inc.nature
                for k, v in inc.stats.to_plain_dict().items():
                    cur.stats.set(k, v)
                for k, v in inc.sp_spread.to_plain_dict().items():
                    cur.sp_spread.set(k, v)

    team.members = [by_slot[k] for k in sorted(by_slot)]
    return canonicalize_team(team, db)


def parse_team_image(
    frame_bgr: np.ndarray,
    ocr: OcrEngine,
    base_team: UserTeam | None = None,
    team_name: str = "識圖錄入隊伍",
    battle_format: Literal["singles", "doubles"] = "doubles",
    db: PokedexDB | None = None,
) -> tuple[str, UserTeam]:
    """Auto-detect Team Summary tab (能力 vs 狀態) and parse all 6 Pokémon into a UserTeam."""
    db = db or get_pokedex_db()
    tab = detect_team_sheet_tab(frame_bgr)
    if tab == "abilities_moves":
        members = parse_abilities_moves_page(frame_bgr, ocr, db)
        return tab, merge_team_pages(base_team, members, "abilities_moves", team_name, battle_format, db)
    if tab == "stats":
        members = parse_stats_page(frame_bgr, ocr, db)
        return tab, merge_team_pages(base_team, members, "stats", team_name, battle_format, db)

    # Fallback: try abilities_moves if 2+ Pokémon match in the 3x2 grid
    members = parse_abilities_moves_page(frame_bgr, ocr, db)
    if len(members) >= 2:
        return "abilities_moves", merge_team_pages(base_team, members, "abilities_moves", team_name, battle_format, db)
    raise ValueError(
        "未能識別為「請選擇要組建的對戰隊伍」的 能力 / 狀態 頁；請切到遊戲內的「對戰隊伍 → 能力 或 狀態」頁面後再抓取或上傳截圖。"
    )
