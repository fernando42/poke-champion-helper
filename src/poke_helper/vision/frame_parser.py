"""Frame-diff gated frame parser combining scene classification, pure-pixel HP, and selective ROI OCR."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db
from poke_helper.vision.history_stitcher import HistoryLogEntry, HistoryModalStitcher, parse_history_modal_frame
from poke_helper.vision.hp_bar import estimate_hp_percent
from poke_helper.vision.ocr_engine import OcrEngine
from poke_helper.vision.roi import RoiProfile, crop_norm, load_roi_profile
from poke_helper.vision.scene_classifier import SceneType, classify_scene


@dataclass
class MoveSlotObservation:
    name: str
    pp_current: int | None = None
    pp_max: int | None = None


@dataclass
class FrameObservation:
    """Structured information extracted from one video frame."""

    timestamp_s: float
    frame_index: int
    scene: SceneType
    player_team_preview: list[tuple[str, str]] = field(default_factory=list)  # (pokemon, item)
    player_active_name: str | None = None
    player_hp_current: int | None = None
    player_hp_max: int | None = None
    player_hp_pct: float | None = None
    opponent_active_name: str | None = None
    opponent_hp_pct: float | None = None
    player_moves: list[MoveSlotObservation] = field(default_factory=list)
    subtitle_text: str | None = None
    history_turn: int | None = None
    history_new_entries: list[HistoryLogEntry] = field(default_factory=list)
    ocr_triggered: bool = False
    frame_ms: float = 0.0
    ocr_ms: float = 0.0


@dataclass
class ParserMetrics:
    """Live low-overhead telemetry exposed on the Web dashboard."""

    frames_processed: int = 0
    ocr_triggered_frames: int = 0
    history_modal_syncs: int = 0
    total_frame_ms: float = 0.0
    total_ocr_ms: float = 0.0

    @property
    def skip_rate_pct(self) -> float:
        if self.frames_processed == 0:
            return 0.0
        return round(100.0 * (1.0 - self.ocr_triggered_frames / self.frames_processed), 1)

    @property
    def avg_frame_ms(self) -> float:
        return round(self.total_frame_ms / max(self.frames_processed, 1), 2)

    @property
    def avg_ocr_ms(self) -> float:
        return round(self.total_ocr_ms / max(self.ocr_triggered_frames, 1), 2)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "frames_processed": self.frames_processed,
            "ocr_triggered_frames": self.ocr_triggered_frames,
            "history_modal_syncs": self.history_modal_syncs,
            "skip_rate_pct": self.skip_rate_pct,
            "avg_frame_ms": self.avg_frame_ms,
            "avg_ocr_ms": self.avg_ocr_ms,
        }


def _white_text_signature(bgr: np.ndarray, size: tuple[int, int] = (128, 32)) -> tuple[np.ndarray, float]:
    """Extract high-brightness white text mask so 3D arena motion does not trigger false diffs."""
    mask = ((bgr[:, :, 0] > 185) & (bgr[:, :, 1] > 185) & (bgr[:, :, 2] > 185)).astype(np.uint8) * 255
    ratio = float(mask.mean()) / 255.0
    return cv2.resize(mask, size, interpolation=cv2.INTER_AREA), ratio


def _mask_change_ratio(a: np.ndarray | None, b: np.ndarray) -> float:
    """Scale-invariant 1 - IoU distance for sparse white-text masks (handles 1-line and multi-line text equally)."""
    if a is None or a.shape != b.shape:
        return 1.0
    ba = a > 32
    bb = b > 32
    union = int(np.count_nonzero(ba | bb))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(ba & bb))
    return 1.0 - (inter / union)


def _mad(a: np.ndarray | None, b: np.ndarray) -> float:
    if a is None or a.shape != b.shape:
        return 999.0
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


class FrameParser:
    """Low-load, diff-gated frame parser for Pokémon Champions Singles."""

    def __init__(
        self,
        profile: RoiProfile | None = None,
        ocr: OcrEngine | None = None,
        db: PokedexDB | None = None,
        enable_live_subtitle_ocr: bool = True,
    ) -> None:
        self.profile = profile or load_roi_profile()
        self.ocr = ocr or OcrEngine(use_cls=False)
        self.db = db or get_pokedex_db()
        self.enable_live_subtitle_ocr = enable_live_subtitle_ocr
        self.history_stitcher = HistoryModalStitcher()
        self.metrics = ParserMetrics()

        self._prev_sub_sig: np.ndarray | None = None
        self._prev_cmd_sig: np.ndarray | None = None
        self._prev_hist_sig: np.ndarray | None = None
        self._team_preview_done: bool = False

    def reset(self) -> None:
        self.history_stitcher.reset()
        self.metrics = ParserMetrics()
        self._prev_sub_sig = None
        self._prev_cmd_sig = None
        self._prev_hist_sig = None
        self._team_preview_done = False

    def parse_frame(self, frame_bgr: np.ndarray, timestamp_s: float = 0.0, frame_index: int = 0) -> FrameObservation:
        t0 = time.perf_counter()
        scene = classify_scene(frame_bgr, self.profile)
        obs = FrameObservation(timestamp_s=timestamp_s, frame_index=frame_index, scene=scene)
        ocr_ms = 0.0

        if scene == SceneType.BATTLE_HISTORY_MODAL:
            body = crop_norm(frame_bgr, self.profile.get_box("history_modal_texts"))
            sig, ratio = _white_text_signature(body, (96, 96))
            if ratio > 0.001 and _mask_change_ratio(self._prev_hist_sig, sig) > 0.25:
                page = parse_history_modal_frame(frame_bgr, self.profile, self.ocr)
                if page is not None:
                    ocr_ms += page.ocr_ms
                    obs.ocr_triggered = True
                    obs.history_turn = page.turn
                    obs.history_new_entries = self.history_stitcher.merge_page(page)
                    self.metrics.history_modal_syncs += 1
                self._prev_hist_sig = sig

        elif scene == SceneType.TEAM_PREVIEW:
            if not self._team_preview_done:
                team: list[tuple[str, str]] = []
                for slot_box in self.profile.get_box_list("team_preview_player_slots"):
                    crop = crop_norm(frame_bgr, slot_box)
                    lines, ms = self.ocr.read_lines(crop, upscale_if_narrow=240)
                    ocr_ms += ms
                    if lines:
                        p_entry, _ = self.db.match_pokemon(lines[0].text)
                        pname = p_entry.zh_hant if p_entry else lines[0].text
                        iname = ""
                        if len(lines) >= 2:
                            i_entry, _ = self.db.match_item(lines[1].text)
                            iname = i_entry.zh_hant if i_entry else lines[1].text
                        team.append((pname, iname))
                if len(team) >= 3:
                    obs.player_team_preview = team
                    obs.ocr_triggered = True
                    self._team_preview_done = True

        elif scene == SceneType.COMMAND_SELECT:
            # Always compute ultra-cheap pure-pixel HP bar percentages (< 0.2 ms)
            obs.opponent_hp_pct = estimate_hp_percent(crop_norm(frame_bgr, self.profile.get_box("opponent_hp_bar")))
            obs.player_hp_pct = estimate_hp_percent(crop_norm(frame_bgr, self.profile.get_box("player_hp_bar")))

            # Diff-gate HUD + move panel OCR so sitting in command select triggers OCR only once!
            opp_card = crop_norm(frame_bgr, self.profile.get_box("opponent_hud_card"))
            pl_card = crop_norm(frame_bgr, self.profile.get_box("player_hud_card"))
            cmd_sig = np.concatenate(
                [
                    cv2.resize(opp_card, (64, 24)).ravel(),
                    cv2.resize(pl_card, (64, 24)).ravel(),
                ]
            )
            if _mad(self._prev_cmd_sig, cmd_sig) > 10.0:
                obs.ocr_triggered = True
                # Opponent HUD (Name + exact HP%)
                opp_lines, ms1 = self.ocr.read_lines(opp_card, upscale_if_narrow=260)
                ocr_ms += ms1
                for ln in opp_lines:
                    m_pct = re.search(r"(\d{1,3})\s*%", ln.text)
                    if m_pct:
                        val = int(m_pct.group(1))
                        if 0 <= val <= 100:
                            obs.opponent_hp_pct = float(val)
                    elif obs.opponent_active_name is None and not re.search(r"\d+:\d+", ln.text):
                        p_entry, score = self.db.match_pokemon(ln.text, min_score=0.52)
                        if p_entry:
                            obs.opponent_active_name = p_entry.zh_hant

                # Player HUD (Name + exact HP/MaxHP)
                pl_lines, ms2 = self.ocr.read_lines(pl_card, upscale_if_narrow=260)
                ocr_ms += ms2
                for ln in pl_lines:
                    m_hp = re.search(r"(\d{1,3})\s*/\s*(\d{2,3})", ln.text)
                    if m_hp:
                        cur, mx = int(m_hp.group(1)), int(m_hp.group(2))
                        if 0 <= cur <= mx and mx > 0:
                            obs.player_hp_current = cur
                            obs.player_hp_max = mx
                            obs.player_hp_pct = round(100.0 * cur / mx, 1)
                    elif obs.player_active_name is None:
                        p_entry, _ = self.db.match_pokemon(ln.text, min_score=0.52)
                        if p_entry:
                            obs.player_active_name = p_entry.zh_hant

                # Player 4 moves + PP
                moves_crop = crop_norm(frame_bgr, self.profile.get_box("player_moves_panel"))
                mv_lines, ms3 = self.ocr.read_lines(moves_crop, upscale_if_narrow=320)
                ocr_ms += ms3
                obs.player_moves = self._parse_move_panel(mv_lines)
                self._prev_cmd_sig = cmd_sig

        elif scene == SceneType.BATTLE_ACTION and self.enable_live_subtitle_ocr:
            sub_crop = crop_norm(frame_bgr, self.profile.get_box("battle_subtitle"))
            sig, ratio = _white_text_signature(sub_crop, (128, 32))
            if 0.0020 < ratio < 0.28 and _mask_change_ratio(self._prev_sub_sig, sig) > 0.32:
                lines, ms = self.ocr.read_lines(sub_crop, upscale_if_narrow=0, min_confidence=0.58)
                ocr_ms += ms
                obs.ocr_triggered = True
                if lines:
                    joined = " ".join(ln.text for ln in lines)
                    # Filter tiny non-sentence noise (single symbol or timer digits)
                    if len(re.sub(r"[\W\d_]+", "", joined)) >= 3:
                        obs.subtitle_text = joined
                self._prev_sub_sig = sig

        frame_ms = (time.perf_counter() - t0) * 1000.0
        obs.frame_ms = frame_ms
        obs.ocr_ms = ocr_ms

        self.metrics.frames_processed += 1
        self.metrics.total_frame_ms += frame_ms
        if obs.ocr_triggered:
            self.metrics.ocr_triggered_frames += 1
            self.metrics.total_ocr_ms += ocr_ms

        return obs

    def _parse_move_panel(self, lines) -> list[MoveSlotObservation]:
        """Extract up to 4 move slots (name + PP) from OCR lines inside player_moves_panel."""
        slots: list[MoveSlotObservation] = []
        # Divide vertical span [0, 1] into 4 equal bands
        for idx in range(4):
            y_lo = idx * 0.25
            y_hi = (idx + 1) * 0.25
            band = [ln for ln in lines if y_lo <= ln.y_center < y_hi]
            if not band:
                continue
            move_name = None
            pp_cur: int | None = None
            pp_max: int | None = None
            band_text = " ".join(ln.text for ln in band)
            m_pp = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", band_text)
            if m_pp:
                pp_cur, pp_max = int(m_pp.group(1)), int(m_pp.group(2))
            for ln in band:
                if any(k in ln.text for k in ("效果", "沒有", "没有", "不好")):
                    continue
                if re.fullmatch(r"[/\d\s]+", ln.text):
                    continue
                m_entry, _ = self.db.match_move(ln.text, min_score=0.58)
                if m_entry:
                    move_name = m_entry.zh_hant
                    break
            if move_name:
                slots.append(MoveSlotObservation(name=move_name, pp_current=pp_cur, pp_max=pp_max))
        return slots
