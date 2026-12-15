"""Parser and scrollable-page stitcher for Pokémon Champions' in-battle History Modal.

The History Modal (< 回合 N >) displays high-contrast structured rows with:
- Colored faction pill badges on the left: Red/Pink = Opponent, Blue/Purple = Player
- Category labels inside pills (招式, HP減少, 持有物, 特性, 狀態, etc.)
- Exact text & numeric HP deltas (e.g. "貓鼬斬 HP 167→7", "擊中了要害！")
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from poke_helper.assistant.pokedex_data import normalize_ocr_text
from poke_helper.vision.ocr_engine import OcrEngine, OcrLine
from poke_helper.vision.roi import RoiProfile, crop_norm


@dataclass(slots=True)
class HistoryLogEntry:
    """Single logical event row extracted from the in-battle History Modal."""

    turn: int
    side: str  # "player" | "opponent" | "neutral"
    tag: str  # e.g. "招式", "HP減少", "持有物", ""
    text: str
    is_highlight: bool = False  # True for yellow critical-hit / special messages

    @property
    def dedup_key(self) -> str:
        return f"{self.turn}|{self.side}|{normalize_ocr_text(self.tag)}|{normalize_ocr_text(self.text)}"


@dataclass
class ParsedHistoryPage:
    """Result of parsing one screenshot of the History Modal."""

    turn: int
    entries: list[HistoryLogEntry] = field(default_factory=list)
    ocr_ms: float = 0.0


def _classify_pill_side(tags_bgr: np.ndarray, y_norm: float) -> str:
    """Inspect pill color around normalized y_norm in the tag column: red=opponent, blue=player."""
    h, w = tags_bgr.shape[:2]
    cy = int(round(y_norm * h))
    y1 = max(0, cy - max(4, int(h * 0.025)))
    y2 = min(h, cy + max(4, int(h * 0.025)))
    x1 = int(w * 0.10)
    x2 = int(w * 0.90)
    patch = tags_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return "neutral"
    b, g, r = patch.reshape(-1, 3).mean(axis=0)
    if r > b + 25 and r > g + 35:
        return "opponent"
    if b > r + 20 and b > 120:
        return "player"
    return "neutral"


def _is_yellow_text(texts_bgr: np.ndarray, line: OcrLine) -> bool:
    h, w = texts_bgr.shape[:2]
    x1 = max(0, int(line.x_min * w))
    x2 = min(w, int(line.x_max * w))
    y1 = max(0, int(line.y_min * h))
    y2 = min(h, int(line.y_max * h))
    patch = texts_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    # Bright yellow pixels: R > 180, G > 160, B < 120
    yellow_mask = (patch[:, :, 2] > 180) & (patch[:, :, 1] > 160) & (patch[:, :, 0] < 125)
    return float(yellow_mask.mean()) > 0.06


def _group_text_lines_into_rows(lines: list[OcrLine], gap_threshold: float = 0.075) -> list[list[OcrLine]]:
    """Group multi-line descriptions belonging to the same event row by Y spacing."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda ln: (ln.y_center, ln.x_min))
    groups: list[list[OcrLine]] = [[ordered[0]]]
    for ln in ordered[1:]:
        prev = groups[-1][-1]
        if (ln.y_center - prev.y_center) <= gap_threshold:
            groups[-1].append(ln)
        else:
            groups.append([ln])
    return groups


def parse_history_modal_frame(
    frame_bgr: np.ndarray,
    profile: RoiProfile,
    ocr: OcrEngine,
) -> ParsedHistoryPage | None:
    """Parse one History Modal screenshot into a turn number and ordered HistoryLogEntry list."""
    turn_crop = crop_norm(frame_bgr, profile.get_box("history_modal_turn_title"))
    tags_crop = crop_norm(frame_bgr, profile.get_box("history_modal_tags"))
    texts_crop = crop_norm(frame_bgr, profile.get_box("history_modal_texts"))

    turn_lines, ms1 = ocr.read_lines(turn_crop, upscale_if_narrow=200)
    turn_str = " ".join(ln.text for ln in turn_lines)
    m = re.search(r"(\d+)", turn_str)
    if not m:
        return None
    turn_num = int(m.group(1))

    tag_lines, ms2 = ocr.read_lines(tags_crop, upscale_if_narrow=240)
    text_lines, ms3 = ocr.read_lines(texts_crop, upscale_if_narrow=0)
    groups = _group_text_lines_into_rows(text_lines)

    entries: list[HistoryLogEntry] = []
    for grp in groups:
        avg_y = sum(ln.y_center for ln in grp) / len(grp)
        joined = " ".join(ln.text for ln in grp)
        # Find nearest tag within +-0.065 normalized vertical window
        matched_tag = ""
        best_dist = 0.065
        for tl in tag_lines:
            dist = abs(tl.y_center - avg_y)
            if dist < best_dist:
                best_dist = dist
                matched_tag = tl.text
        side = _classify_pill_side(tags_crop, avg_y) if matched_tag else "neutral"
        if side == "neutral":
            if joined.startswith(("對手", "对手")):
                side = "opponent"
            elif joined.startswith("上吧"):
                side = "player"
        is_hl = any(_is_yellow_text(texts_crop, ln) for ln in grp)
        entries.append(
            HistoryLogEntry(
                turn=turn_num,
                side=side,
                tag=matched_tag,
                text=joined,
                is_highlight=is_hl,
            )
        )
    return ParsedHistoryPage(turn=turn_num, entries=entries, ocr_ms=ms1 + ms2 + ms3)


class HistoryModalStitcher:
    """Merges scrolled pages of the in-battle History Modal per turn without duplicating lines."""

    def __init__(self) -> None:
        self._turns: dict[int, list[HistoryLogEntry]] = {}

    def reset(self) -> None:
        self._turns.clear()

    def merge_page(self, page: ParsedHistoryPage) -> list[HistoryLogEntry]:
        """Stitch a newly observed page into the stored turn history; return newly added entries."""
        existing = self._turns.setdefault(page.turn, [])
        if not page.entries:
            return []
        if not existing:
            existing.extend(page.entries)
            return list(page.entries)

        existing_keys = [e.dedup_key for e in existing]
        new_keys = [e.dedup_key for e in page.entries]

        # Try suffix-prefix overlap alignment (standard downward scrolling)
        max_overlap = min(len(existing_keys), len(new_keys))
        overlap = 0
        for k in range(max_overlap, 0, -1):
            if existing_keys[-k:] == new_keys[:k]:
                overlap = k
                break

        added: list[HistoryLogEntry] = []
        if overlap > 0:
            for entry in page.entries[overlap:]:
                if entry.dedup_key not in existing_keys:
                    existing.append(entry)
                    existing_keys.append(entry.dedup_key)
                    added.append(entry)
        else:
            # Fallback: append any unseen entries in order
            seen = set(existing_keys)
            for entry in page.entries:
                if entry.dedup_key not in seen:
                    existing.append(entry)
                    seen.add(entry.dedup_key)
                    added.append(entry)
        return added

    def get_turn_entries(self, turn: int) -> list[HistoryLogEntry]:
        return list(self._turns.get(turn, []))

    def get_all_turns(self) -> dict[int, list[HistoryLogEntry]]:
        return {t: list(v) for t, v in sorted(self._turns.items())}
