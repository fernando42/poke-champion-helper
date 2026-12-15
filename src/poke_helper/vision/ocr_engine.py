"""Lightweight local RapidOCR wrapper optimized for low-latency ROI inference."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


@dataclass(slots=True)
class OcrLine:
    """Single recognized text box with normalized coordinates within its cropped ROI."""

    text: str
    confidence: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x_min + self.x_max)


class OcrEngine:
    """Singleton-friendly RapidOCR wrapper with cls disabled for faster CPU execution."""

    def __init__(self, use_cls: bool = False, min_confidence: float = 0.50) -> None:
        self.min_confidence = min_confidence
        self._engine = RapidOCR(use_cls=use_cls)

    def read_lines(
        self,
        image_bgr: np.ndarray,
        upscale_if_narrow: int = 260,
        min_confidence: float | None = None,
    ) -> tuple[list[OcrLine], float]:
        """Run OCR on a cropped BGR ROI and return (lines sorted top-to-bottom, elapsed_ms)."""
        if image_bgr is None or image_bgr.size == 0:
            return [], 0.0

        h, w = image_bgr.shape[:2]
        roi = image_bgr
        scale = 1.0
        if upscale_if_narrow and w < upscale_if_narrow:
            scale = 1.5
            roi = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        rh, rw = roi.shape[:2]
        t0 = time.perf_counter()
        result, _ = self._engine(roi)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        thresh = self.min_confidence if min_confidence is None else min_confidence
        lines: list[OcrLine] = []
        for item in result or []:
            box, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text or score < thresh:
                continue
            xs = [pt[0] / max(rw, 1) for pt in box]
            ys = [pt[1] / max(rh, 1) for pt in box]
            lines.append(
                OcrLine(
                    text=text,
                    confidence=score,
                    x_min=min(xs),
                    y_min=min(ys),
                    x_max=max(xs),
                    y_max=max(ys),
                )
            )
        lines.sort(key=lambda ln: (round(ln.y_center, 2), ln.x_min))
        return lines, elapsed_ms
