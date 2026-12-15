"""Unit tests for pure-pixel HSV HP bar percentage estimation."""

from __future__ import annotations

import numpy as np

from poke_helper.vision.hp_bar import estimate_hp_percent


def _make_hp_bar(fill_ratio: float, color_bgr: tuple[int, int, int], w: int = 200, h: int = 20) -> np.ndarray:
    img = np.full((h, w, 3), (30, 30, 35), dtype=np.uint8)
    filled_w = int(round(w * fill_ratio))
    if filled_w > 0:
        img[3 : h - 3, :filled_w] = color_bgr
    return img


def test_hp_bar_green_full():
    img = _make_hp_bar(1.0, (60, 230, 80))
    pct = estimate_hp_percent(img)
    assert pct is not None and abs(pct - 100.0) <= 1.5


def test_hp_bar_green_75():
    img = _make_hp_bar(0.75, (60, 230, 80))
    pct = estimate_hp_percent(img)
    assert pct is not None and abs(pct - 75.0) <= 1.5


def test_hp_bar_yellow_42():
    img = _make_hp_bar(0.42, (30, 220, 240))
    pct = estimate_hp_percent(img)
    assert pct is not None and abs(pct - 42.0) <= 1.5


def test_hp_bar_red_15():
    img = _make_hp_bar(0.15, (50, 50, 240))
    pct = estimate_hp_percent(img)
    assert pct is not None and abs(pct - 15.0) <= 1.5


def test_hp_bar_empty_zero():
    img = _make_hp_bar(0.0, (0, 0, 0))
    pct = estimate_hp_percent(img)
    assert pct == 0.0
