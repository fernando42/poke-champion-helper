"""Ultra-fast (< 1 ms) pure-pixel scene classifier for Pokémon Champions Singles."""

from __future__ import annotations

from enum import Enum

import cv2
import numpy as np

from poke_helper.vision.roi import RoiProfile, crop_norm


class SceneType(str, Enum):
    UNKNOWN = "unknown"
    TEAM_PREVIEW = "team_preview"
    BATTLE_INTRO = "battle_intro"
    COMMAND_SELECT = "command_select"
    STATUS_MODAL = "status_modal"
    BATTLE_HISTORY_MODAL = "battle_history_modal"
    BATTLE_RESULT = "battle_result"
    BATTLE_ACTION = "battle_action"


def _mean_bgr(region: np.ndarray) -> tuple[float, float, float]:
    m = region.reshape(-1, 3).mean(axis=0)
    return float(m[0]), float(m[1]), float(m[2])


def classify_scene(frame_bgr: np.ndarray, profile: RoiProfile) -> SceneType:
    """Classify the current game screen using fast pixel color/geometry cues (< 1 ms)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return SceneType.UNKNOWN

    # 1. Battle History Modal (< 回合 N >):
    # Distinctive uniform purple-blue header bar spanning x=0.18..0.82, y=0.05..0.11
    # AND dark translucent purple body with vertical white scrollbar near x=0.812..0.822.
    hdr = crop_norm(frame_bgr, profile.get_box("history_modal_header_bar"))
    hb, hg, hr = _mean_bgr(hdr)
    hdr_std = float(hdr.std())
    scrollbar = crop_norm(frame_bgr, (0.810, 0.14, 0.824, 0.86))
    white_scroll_ratio = float(
        ((scrollbar[:, :, 0] > 180) & (scrollbar[:, :, 1] > 180) & (scrollbar[:, :, 2] > 180)).mean()
    )
    if hb > 135 and hb > hg + 25 and hb > hr + 25 and hdr_std < 55 and white_scroll_ratio > 0.04:
        return SceneType.BATTLE_HISTORY_MODAL

    # 2. Status Modal (能力 / 狀態):
    # Bright lime-yellow active tab inside status_modal_tabs + crimson opponent column on right.
    tabs = crop_norm(frame_bgr, profile.get_box("status_modal_tabs"))
    tabs_hsv = cv2.cvtColor(tabs, cv2.COLOR_BGR2HSV)
    lime_ratio = float(cv2.inRange(tabs_hsv, (25, 120, 150), (55, 255, 255)).mean() / 255.0)
    right_col = crop_norm(frame_bgr, (0.76, 0.22, 0.86, 0.82))
    rb, rg, rr = _mean_bgr(right_col)
    if lime_ratio > 0.12 and rr > rg + 30:
        return SceneType.STATUS_MODAL

    # 3. Team Preview (選隊預覽):
    # Left 6 lavender-blue cards (B > R + 30) AND right 6 crimson cards (R > G + 45).
    left_team = crop_norm(frame_bgr, (0.14, 0.16, 0.30, 0.82))
    lb, lg, lr = _mean_bgr(left_team)
    if lb > 140 and lb > lr + 30 and rr > 100 and rr > rg + 45:
        return SceneType.TEAM_PREVIEW

    # 4. Command Select (選招介面):
    # Right column has 4 dark-blue/purple move buttons + white pill outline + top-right opponent HP bar.
    moves_panel = crop_norm(frame_bgr, profile.get_box("player_moves_panel"))
    mb, mg, mr = _mean_bgr(moves_panel)
    opp_card = crop_norm(frame_bgr, profile.get_box("opponent_hud_card"))
    ob, og, or_ = _mean_bgr(opp_card)
    # Opponent card top banner is bright magenta/red (R > G + 25), move buttons are rich blue-indigo (B > R + 25)
    if mb > 110 and mb > mr + 25 and or_ > og + 15:
        return SceneType.COMMAND_SELECT

    # 5. Split-Screen Trainer Banner Pair (Intro VS screen vs Post-Battle Win/Loss Result screen):
    # Inner left blue nameplate (0.19, 0.86, 0.37, 0.95) & inner right crimson nameplate (0.63, 0.86, 0.80, 0.95)
    lban = crop_norm(frame_bgr, (0.19, 0.86, 0.37, 0.95))
    lb_in, lg_in, lr_in = _mean_bgr(lban)
    rban = crop_norm(frame_bgr, (0.63, 0.86, 0.80, 0.95))
    rb_in, rg_in, rr_in = _mean_bgr(rban)
    if (
        lb_in > 110
        and lb_in > lr_in + 55
        and lb_in > lg_in + 55
        and rr_in > 115
        and rr_in > rb_in + 50
        and rr_in > rg_in + 75
    ):
        lw = crop_norm(frame_bgr, (0.08, 0.87, 0.16, 0.95))
        lwb, _, lwr = _mean_bgr(lw)
        rw = crop_norm(frame_bgr, (0.84, 0.87, 0.92, 0.95))
        _, rwg, rwr = _mean_bgr(rw)
        if (lwb > 130 and lwb > lwr + 50) and (rwr > 130 and rwr > rwg + 50):
            return SceneType.BATTLE_INTRO
        return SceneType.BATTLE_RESULT

    # 6. Live Battle Action (animation / subtitles / transitions / rank result overlays)
    return SceneType.BATTLE_ACTION
