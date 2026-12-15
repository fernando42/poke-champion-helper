"""Pure-pixel HSV HP bar percentage analyzer (< 0.2 ms, zero neural network overhead)."""

from __future__ import annotations

import cv2
import numpy as np


def estimate_hp_percent(hp_bar_bgr: np.ndarray) -> float | None:
    """Estimate remaining HP percentage (0.0 - 100.0) from a cropped HP bar BGR image.

    Pokémon Champions uses bright green (>50%), yellow (20-50%), and red (<20%)
    horizontal bars on a dark background. We project active HP pixels along the
    horizontal axis and measure the filled span ratio.
    """
    if hp_bar_bgr is None or hp_bar_bgr.size == 0:
        return None
    h, w = hp_bar_bgr.shape[:2]
    if w < 10 or h < 3:
        return None

    # Use central vertical band to avoid top/bottom border bevels and overlaid text
    y1 = max(0, int(h * 0.20))
    y2 = max(y1 + 1, int(h * 0.75))
    band = hp_bar_bgr[y1:y2, :]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)

    # Green HP: H in [35, 90], S >= 90, V >= 100
    mask_green = cv2.inRange(hsv, (35, 90, 100), (90, 255, 255))
    # Yellow HP: H in [16, 35], S >= 110, V >= 120
    mask_yellow = cv2.inRange(hsv, (16, 110, 120), (35, 255, 255))
    # Red HP: H in [0, 14] or [168, 180], S >= 110, V >= 110
    mask_red1 = cv2.inRange(hsv, (0, 110, 110), (14, 255, 255))
    mask_red2 = cv2.inRange(hsv, (168, 110, 110), (180, 255, 255))

    mask = mask_green | mask_yellow | mask_red1 | mask_red2
    col_fill = (mask > 0).mean(axis=0)  # fraction of rows active per x-column
    active_cols = np.where(col_fill >= 0.35)[0]

    if active_cols.size == 0:
        # Check if the bar area is genuinely dark (empty HP = 0%) vs non-HP scene
        dark_ratio = float((hsv[:, :, 2] < 95).mean())
        if dark_ratio > 0.55:
            return 0.0
        return None

    # Measure rightmost contiguous filled edge relative to full width
    filled_width = float(active_cols[-1] + 1)
    pct = max(0.0, min(100.0, (filled_width / float(w)) * 100.0))
    return round(pct, 1)
