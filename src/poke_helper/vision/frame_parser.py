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
class ActiveSlotObservation:
    """One active Pokémon HUD card (slot 0 or slot 1 in Doubles, slot 0 in Singles)."""

    slot_index: int
    name: str | None = None
    hp_current: int | None = None
    hp_max: int | None = None
    hp_pct: float | None = None
    hp_is_exact: bool = False
    is_selecting_command: bool = False
    name_confidence: float = 1.0


@dataclass
class FrameObservation:
    """Structured information extracted from one video frame."""

    timestamp_s: float
    frame_index: int
    scene: SceneType
    detected_format: str | None = None  # "singles" | "doubles"
    detected_format_confidence: str = "strong"  # "none" | "weak" | "strong"
    battle_ended_signal: str | None = None
    field_banner_text: str | None = None
    player_team_preview: list[tuple[str, str]] = field(default_factory=list)  # (pokemon, item)
    player_active_name: str | None = None
    player_hp_current: int | None = None
    player_hp_max: int | None = None
    player_hp_pct: float | None = None
    opponent_active_name: str | None = None
    opponent_hp_pct: float | None = None
    opponent_hp_is_exact: bool = False
    player_active_slots: list[ActiveSlotObservation] = field(default_factory=list)
    opponent_active_slots: list[ActiveSlotObservation] = field(default_factory=list)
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
    dropped_frames: int = 0
    effective_fps: float = 0.0
    total_frame_ms: float = 0.0
    total_ocr_ms: float = 0.0
    _first_frame_ts: float | None = field(default=None, repr=False)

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
            "dropped_frames": self.dropped_frames,
            "effective_fps": self.effective_fps,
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


def _has_lime_glow(card_bgr: np.ndarray) -> bool:
    """Detect the bright yellow-green glowing border around the active player slot selecting a move."""
    if card_bgr is None or card_bgr.size == 0:
        return False
    hsv = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2HSV)
    # Inspect outer top/left rim where the glow border sits
    h, w = hsv.shape[:2]
    top_rim = hsv[: max(4, int(h * 0.14)), :]
    lime = cv2.inRange(top_rim, (24, 120, 160), (55, 255, 255))
    return float((lime > 0).mean()) > 0.15


def _detect_format_from_text(text: str, allow_digits: bool = False) -> str | None:
    """Detect 'doubles' vs 'singles' from 5-language official battle header/prompt text."""
    if not text:
        return None
    low = text.lower()
    if any(k in text or k in low for k in ("雙打", "双打", "double", "ダブル", "더블")):
        return "doubles"
    if any(k in text or k in low for k in ("單打", "单打", "single", "シングル", "싱글")):
        return "singles"
    if allow_digits:
        if "/4" in text or "4" in text:
            return "doubles"
        if "/3" in text or "3" in text:
            return "singles"
    return None


def _detect_doubles_hud(frame_bgr: np.ndarray, profile: RoiProfile, format_hint: str | None = None) -> bool:
    """Fast (< 0.2ms) pure-pixel check whether 2nd Doubles HUD cards exist on screen."""
    if format_hint == "doubles":
        return True
    if "doubles_opponent_slot_0" not in profile.rois or "doubles_player_slot_1" not in profile.rois:
        return False
    opp0_top = crop_norm(frame_bgr, (0.655, 0.025, 0.765, 0.072))
    ob, og, or_ = opp0_top.reshape(-1, 3).mean(axis=0)
    pl1_top = crop_norm(frame_bgr, (0.245, 0.878, 0.355, 0.922))
    pb, pg, pr = pl1_top.reshape(-1, 3).mean(axis=0)
    # Opponent slot 0 has bright magenta-red top bar; player slot 1 has rich blue-purple top bar
    has_opp0 = (or_ > og + 25) and (or_ > 110)
    has_pl1 = (pb > pr + 20) and (pb > 115)
    if format_hint == "singles":
        return bool(has_opp0 and has_pl1)
    return bool(has_opp0 or has_pl1)


class FrameParser:
    """Low-load, diff-gated frame parser for Pokémon Champions Singles & Doubles."""

    def __init__(
        self,
        profile: RoiProfile | None = None,
        ocr: OcrEngine | None = None,
        db: PokedexDB | None = None,
        enable_live_subtitle_ocr: bool = True,
        format_hint: str | None = None,
    ) -> None:
        self.profile = profile or load_roi_profile()
        self.ocr = ocr or OcrEngine(use_cls=False)
        self.db = db or get_pokedex_db()
        self.enable_live_subtitle_ocr = enable_live_subtitle_ocr
        self.format_hint: str | None = format_hint
        self.history_stitcher = HistoryModalStitcher()
        self.metrics = ParserMetrics()

        self._prev_sub_sig: np.ndarray | None = None
        self._prev_hist_sig: np.ndarray | None = None
        self._prev_result_sig: np.ndarray | None = None
        self._prev_field_sig: np.ndarray | None = None
        self._cached_field_text: str | None = None
        self._prev_opp_sigs: dict[int, np.ndarray] = {}
        self._cached_opp_slots: dict[int, ActiveSlotObservation] = {}
        self._prev_pl_sigs: dict[int, np.ndarray] = {}
        self._cached_pl_slots: dict[int, ActiveSlotObservation] = {}
        self._prev_moves_sig: np.ndarray | None = None
        self._cached_moves: list[MoveSlotObservation] = []
        self._team_preview_done: bool = False
        self._team_preview_format_done: bool = False
        self._battle_intro_done: bool = False

    def reset_for_new_battle(self) -> None:
        """Reset per-match deduplication gates while keeping cumulative metrics and format_hint."""
        self.history_stitcher.reset()
        self._prev_sub_sig = None
        self._prev_hist_sig = None
        self._prev_result_sig = None
        self._prev_field_sig = None
        self._cached_field_text = None
        self._prev_opp_sigs.clear()
        self._cached_opp_slots.clear()
        self._prev_pl_sigs.clear()
        self._cached_pl_slots.clear()
        self._prev_moves_sig = None
        self._cached_moves.clear()
        self._team_preview_done = False
        self._team_preview_format_done = False
        self._battle_intro_done = False

    def reset(self) -> None:
        self.reset_for_new_battle()
        self.metrics = ParserMetrics()

    def parse_frame(self, frame_bgr: np.ndarray, timestamp_s: float = 0.0, frame_index: int = 0) -> FrameObservation:
        t0 = time.perf_counter()
        scene = classify_scene(frame_bgr, self.profile)
        obs = FrameObservation(
            timestamp_s=timestamp_s,
            frame_index=frame_index,
            scene=scene,
            detected_format_confidence="none",
        )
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

        elif scene == SceneType.BATTLE_INTRO:
            if not self._battle_intro_done:
                top_crop = crop_norm(frame_bgr, (0.38, 0.02, 0.62, 0.16))
                intro_lines, ms_i = self.ocr.read_lines(top_crop, upscale_if_narrow=240)
                ocr_ms += ms_i
                obs.ocr_triggered = True
                fmt = _detect_format_from_text(" ".join(ln.text for ln in intro_lines), allow_digits=False)
                if fmt:
                    obs.detected_format = fmt
                    obs.detected_format_confidence = "strong"
                self._battle_intro_done = True

        elif scene == SceneType.BATTLE_RESULT:
            obs.battle_ended_signal = "result_split_screen"

        elif scene == SceneType.TEAM_PREVIEW:
            if not self._team_preview_format_done:
                # 1) Explicit top header ("單打對戰" vs "雙打對戰") with padded 2x upscale
                hdr_box = (
                    self.profile.get_box("team_preview_header")
                    if "team_preview_header" in self.profile.rois
                    else (0.42, 0.01, 0.60, 0.08)
                )
                hdr_crop = crop_norm(frame_bgr, hdr_box)
                hdr_pad = cv2.copyMakeBorder(
                    cv2.resize(hdr_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC),
                    14, 14, 20, 20, cv2.BORDER_CONSTANT, value=(30, 20, 40),
                )
                hdr_lines, ms_h = self.ocr.read_lines(hdr_pad, upscale_if_narrow=0, min_confidence=0.35)
                ocr_ms += ms_h
                fmt = _detect_format_from_text(" ".join(ln.text for ln in hdr_lines), allow_digits=False)

                # 2) Fallback: prompt ("請選出3隻" vs "請選出4隻")
                if fmt is None:
                    prompt_lines, ms_p = self.ocr.read_lines(
                        crop_norm(frame_bgr, self.profile.get_box("team_preview_prompt")),
                        upscale_if_narrow=220,
                        min_confidence=0.35,
                    )
                    ocr_ms += ms_p
                    fmt = _detect_format_from_text(" ".join(ln.text for ln in prompt_lines), allow_digits=True)

                # 3) Fallback: bottom-left selection counter pill ("0/3" vs "0/4")
                if fmt is None:
                    cnt_crop = crop_norm(frame_bgr, (0.145, 0.845, 0.245, 0.905))
                    cnt_pad = cv2.copyMakeBorder(
                        cv2.resize(cnt_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC),
                        12, 12, 16, 16, cv2.BORDER_CONSTANT, value=(35, 30, 75),
                    )
                    cnt_lines, ms_c = self.ocr.read_lines(cnt_pad, upscale_if_narrow=0, min_confidence=0.35)
                    ocr_ms += ms_c
                    fmt = _detect_format_from_text(" ".join(ln.text for ln in cnt_lines), allow_digits=True)

                if fmt is not None:
                    obs.detected_format = fmt
                    obs.detected_format_confidence = "strong"
                    obs.ocr_triggered = True
                    self._team_preview_format_done = True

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
            is_doubles = _detect_doubles_hud(frame_bgr, self.profile, format_hint=self.format_hint)
            obs.detected_format = "doubles" if is_doubles else "singles"
            obs.detected_format_confidence = "weak"

            opp_boxes = (
                [
                    (0, self.profile.get_box("doubles_opponent_slot_0"), self.profile.get_box("doubles_opponent_slot_0_hp_bar")),
                    (1, self.profile.get_box("doubles_opponent_slot_1"), self.profile.get_box("doubles_opponent_slot_1_hp_bar")),
                ]
                if is_doubles
                else [(0, self.profile.get_box("opponent_hud_card"), self.profile.get_box("opponent_hp_bar"))]
            )
            pl_boxes = (
                [
                    (0, self.profile.get_box("doubles_player_slot_0"), self.profile.get_box("doubles_player_slot_0_hp_bar")),
                    (1, self.profile.get_box("doubles_player_slot_1"), self.profile.get_box("doubles_player_slot_1_hp_bar")),
                ]
                if is_doubles
                else [(0, self.profile.get_box("player_hud_card"), self.profile.get_box("player_hp_bar"))]
            )

            # Per-ROI diff gating: only OCR the specific card/panel/banner whose visual signature changed
            if "field_status_banner" in self.profile.rois:
                fb_crop = crop_norm(frame_bgr, self.profile.get_box("field_status_banner"))
                fb_sig = cv2.resize(fb_crop, (48, 16)).ravel()
                if _mad(self._prev_field_sig, fb_sig) > 9.0:
                    _, fb_ratio = _white_text_signature(fb_crop, (64, 16))
                    if fb_ratio > 0.004:
                        fb_lines, ms_fb = self.ocr.read_lines(fb_crop, upscale_if_narrow=240)
                        ocr_ms += ms_fb
                        obs.ocr_triggered = True
                        self._cached_field_text = " ".join(ln.text for ln in fb_lines) if fb_lines else None
                    else:
                        self._cached_field_text = None
                    self._prev_field_sig = fb_sig
                obs.field_banner_text = self._cached_field_text

            # Parse Opponent active HUD card(s) independently
            for slot_idx, card_box, bar_box in opp_boxes:
                card = crop_norm(frame_bgr, card_box)
                opp_sig = cv2.resize(card, (48, 24)).ravel()
                hp_est = estimate_hp_percent(crop_norm(frame_bgr, bar_box))
                if _mad(self._prev_opp_sigs.get(slot_idx), opp_sig) > 9.0:
                    obs.ocr_triggered = True
                    slot_obs = ActiveSlotObservation(slot_index=slot_idx, hp_pct=hp_est)
                    opp_lines, ms1 = self.ocr.read_lines(card, upscale_if_narrow=360)
                    ocr_ms += ms1
                    joined_opp = " ".join(ln.text for ln in opp_lines)
                    m_pct = re.search(r"(\d{1,3})\s*%", joined_opp)
                    if m_pct:
                        val = int(m_pct.group(1))
                        if 0 <= val <= 100:
                            slot_obs.hp_pct = float(val)
                            slot_obs.hp_is_exact = True
                    for ln in opp_lines:
                        if re.search(r"\d+\s*%|\d+:\d+", ln.text):
                            continue
                        p_entry, score = self.db.match_pokemon(ln.text, min_score=0.52)
                        if p_entry:
                            slot_obs.name = p_entry.zh_hant
                            slot_obs.name_confidence = float(min(ln.confidence, score))
                            break
                    # Fallback: dedicated padded 2x crop of the top name strip if whole-card OCR missed the name
                    if slot_obs.name is None and card.shape[0] >= 16 and card.shape[1] >= 40:
                        ch, cw = card.shape[:2]
                        name_strip = card[: int(ch * 0.46), int(cw * 0.25) : int(cw * 0.88)]
                        name_up = cv2.resize(name_strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                        padded = cv2.copyMakeBorder(
                            name_up, 18, 18, 24, 24, cv2.BORDER_CONSTANT, value=(60, 40, 120)
                        )
                        n_lines, ms_n = self.ocr.read_lines(padded, upscale_if_narrow=0, min_confidence=0.35)
                        ocr_ms += ms_n
                        for ln in n_lines:
                            p_entry, score = self.db.match_pokemon(ln.text, min_score=0.50)
                            if p_entry:
                                slot_obs.name = p_entry.zh_hant
                                slot_obs.name_confidence = float(min(ln.confidence, score))
                                break
                    self._prev_opp_sigs[slot_idx] = opp_sig
                    if slot_obs.name:
                        self._cached_opp_slots[slot_idx] = slot_obs
                        obs.opponent_active_slots.append(slot_obs)
                    else:
                        self._cached_opp_slots.pop(slot_idx, None)
                elif slot_idx in self._cached_opp_slots:
                    cached_o = self._cached_opp_slots[slot_idx]
                    obs.opponent_active_slots.append(
                        ActiveSlotObservation(
                            slot_index=cached_o.slot_index,
                            name=cached_o.name,
                            hp_pct=cached_o.hp_pct if cached_o.hp_is_exact else hp_est,
                            hp_is_exact=cached_o.hp_is_exact,
                            name_confidence=cached_o.name_confidence,
                        )
                    )

            # Parse Player active HUD card(s) independently
            for slot_idx, card_box, bar_box in pl_boxes:
                card = crop_norm(frame_bgr, card_box)
                pl_sig = cv2.resize(card, (48, 24)).ravel()
                hp_est = estimate_hp_percent(crop_norm(frame_bgr, bar_box))
                sel_cmd = _has_lime_glow(card) if is_doubles else True
                if _mad(self._prev_pl_sigs.get(slot_idx), pl_sig) > 9.0:
                    obs.ocr_triggered = True
                    slot_obs = ActiveSlotObservation(
                        slot_index=slot_idx,
                        hp_pct=hp_est,
                        is_selecting_command=sel_cmd,
                    )
                    pl_lines, ms2 = self.ocr.read_lines(card, upscale_if_narrow=360)
                    ocr_ms += ms2
                    joined_pl = " ".join(ln.text for ln in pl_lines)
                    # Italic '/' in Champions HP often OCRs as '7' (e.g. "199 7199" or "1517151")
                    m_hp = re.search(r"(\d{1,3})\s*/\s*(\d{2,3})", joined_pl) or re.search(
                        r"(\d{2,3})\s*7\s*(\d{2,3})", joined_pl
                    )
                    if m_hp:
                        cur, mx = int(m_hp.group(1)), int(m_hp.group(2))
                        if 0 <= cur <= mx and mx >= 20:
                            slot_obs.hp_current = cur
                            slot_obs.hp_max = mx
                            slot_obs.hp_pct = round(100.0 * cur / mx, 1)
                            slot_obs.hp_is_exact = True
                    for ln in pl_lines:
                        if re.fullmatch(r"[\d/\s]+", ln.text):
                            continue
                        p_entry, score = self.db.match_pokemon(ln.text, min_score=0.52)
                        if p_entry:
                            slot_obs.name = p_entry.zh_hant
                            slot_obs.name_confidence = float(min(ln.confidence, score))
                            break
                    self._prev_pl_sigs[slot_idx] = pl_sig
                    if slot_obs.name:
                        self._cached_pl_slots[slot_idx] = slot_obs
                        obs.player_active_slots.append(slot_obs)
                    else:
                        self._cached_pl_slots.pop(slot_idx, None)
                elif slot_idx in self._cached_pl_slots:
                    cached_p = self._cached_pl_slots[slot_idx]
                    obs.player_active_slots.append(
                        ActiveSlotObservation(
                            slot_index=cached_p.slot_index,
                            name=cached_p.name,
                            hp_current=cached_p.hp_current,
                            hp_max=cached_p.hp_max,
                            hp_pct=cached_p.hp_pct if cached_p.hp_is_exact else hp_est,
                            hp_is_exact=cached_p.hp_is_exact,
                            is_selecting_command=sel_cmd,
                            name_confidence=cached_p.name_confidence,
                        )
                    )

            # Mirror slot 0 (or command-selecting slot) to legacy single fields for backwards compatibility
            if obs.opponent_active_slots:
                o0 = obs.opponent_active_slots[0]
                obs.opponent_active_name = o0.name
                obs.opponent_hp_pct = o0.hp_pct
                obs.opponent_hp_is_exact = o0.hp_is_exact
            if obs.player_active_slots:
                p_sel = next((s for s in obs.player_active_slots if s.is_selecting_command), obs.player_active_slots[0])
                obs.player_active_name = p_sel.name
                obs.player_hp_current = p_sel.hp_current
                obs.player_hp_max = p_sel.hp_max
                obs.player_hp_pct = p_sel.hp_pct

            # Player 4 moves + PP (per-panel diff gated)
            moves_crop = crop_norm(frame_bgr, self.profile.get_box("player_moves_panel"))
            mv_sig = cv2.resize(moves_crop, (48, 32)).ravel()
            if _mad(self._prev_moves_sig, mv_sig) > 9.0:
                obs.ocr_triggered = True
                mv_lines, ms3 = self.ocr.read_lines(moves_crop, upscale_if_narrow=320)
                ocr_ms += ms3
                self._cached_moves = self._parse_move_panel(mv_lines)
                self._prev_moves_sig = mv_sig
            obs.player_moves = list(self._cached_moves)

            if len(obs.opponent_active_slots) >= 2 or len(obs.player_active_slots) >= 2:
                obs.detected_format = "doubles"
                obs.detected_format_confidence = "strong"

        elif scene == SceneType.BATTLE_ACTION:
            if self.enable_live_subtitle_ocr:
                sub_crop = crop_norm(frame_bgr, self.profile.get_box("battle_subtitle"))
                sig, ratio = _white_text_signature(sub_crop, (128, 32))
                if 0.0020 < ratio < 0.28 and _mask_change_ratio(self._prev_sub_sig, sig) > 0.24:
                    lines, ms = self.ocr.read_lines(sub_crop, upscale_if_narrow=0, min_confidence=0.58)
                    ocr_ms += ms
                    obs.ocr_triggered = True
                    if lines:
                        joined = " ".join(ln.text for ln in lines)
                        # Filter tiny non-sentence noise (single symbol or timer digits)
                        if len(re.sub(r"[\W\d_]+", "", joined)) >= 3:
                            obs.subtitle_text = joined
                            low_sub = joined.lower()
                            if any(
                                k in joined or k in low_sub
                                for k in (
                                    "戰勝了", "战胜了", "獲得了勝利", "获得了胜利", "輸給了", "输给了", "投降",
                                    "won the battle", "lost the battle", "forfeited", "surrendered",
                                    "勝利した", "敗北した", "降参", "승리했다", "패배했다", "항복",
                                )
                            ):
                                obs.battle_ended_signal = "end_subtitle"
                    self._prev_sub_sig = sig

            # Check purple-indigo Ranked Result card / Main Lobby return overlay
            if obs.battle_ended_signal is None:
                rcard = crop_norm(frame_bgr, (0.50, 0.19, 0.85, 0.50))
                cb, cg, cr = rcard.reshape(-1, 3).mean(axis=0)
                is_purple_card = cb > 105 and cb > cg + 40 and cb > cr + 20 and float(rcard.std()) < 62.0
                if is_purple_card:
                    right_region = crop_norm(frame_bgr, (0.49, 0.17, 0.86, 0.83))
                    r_sig, r_ratio = _white_text_signature(right_region, (96, 64))
                    if r_ratio > 0.005 and _mask_change_ratio(self._prev_result_sig, r_sig) > 0.25:
                        res_lines, ms_r = self.ocr.read_lines(right_region, upscale_if_narrow=0, min_confidence=0.55)
                        ocr_ms += ms_r
                        obs.ocr_triggered = True
                        res_joined = " ".join(ln.text for ln in res_lines)
                        res_low = res_joined.lower()
                        if any(
                            k in res_joined or k in res_low
                            for k in ("vp", "球級", "球级", "獲得", "获得", "連勝", "连胜", "級別", "级别", "rank", "ランク", "랭크")
                        ) or (
                            "盒子" in res_joined
                            and any(k in res_joined for k in ("訓練", "训练", "商店", "錄用", "录用"))
                        ):
                            obs.battle_ended_signal = "rank_result_or_lobby"
                        self._prev_result_sig = r_sig

        frame_ms = (time.perf_counter() - t0) * 1000.0
        obs.frame_ms = frame_ms
        obs.ocr_ms = ocr_ms

        now_m = time.perf_counter()
        if self.metrics._first_frame_ts is None:
            self.metrics._first_frame_ts = now_m
        self.metrics.frames_processed += 1
        elapsed_total = max(0.001, now_m - self.metrics._first_frame_ts)
        if self.metrics.frames_processed >= 2:
            self.metrics.effective_fps = round((self.metrics.frames_processed - 1) / elapsed_total, 2)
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
