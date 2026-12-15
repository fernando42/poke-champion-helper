"""Windows screen / region capture via mss (for scrcpy or capture card windows)."""

from __future__ import annotations

import threading
import time
from typing import Iterator

import cv2
import mss
import numpy as np

from poke_helper.capture.base import CapturedFrame, FrameSource


class WindowCapture(FrameSource):
    """Capture a screen monitor or bounding box region at low FPS."""

    def __init__(
        self,
        monitor_index: int = 1,
        region: tuple[int, int, int, int] | None = None,  # (left, top, width, height)
        target_fps: float = 2.0,
        resize_width: int | None = 1600,
    ) -> None:
        self.monitor_index = monitor_index
        self.region = region
        self.target_fps = max(0.5, target_fps)
        self.resize_width = resize_width
        self._stop_event = threading.Event()

    def start(self) -> None:
        self._stop_event.clear()

    def stop(self) -> None:
        self._stop_event.set()

    def frames(self) -> Iterator[CapturedFrame]:
        interval = 1.0 / self.target_fps
        frame_idx = 0
        t0 = time.monotonic()
        with mss.mss() as sct:
            if self.region is not None:
                left, top, width, height = self.region
                box = {"left": left, "top": top, "width": width, "height": height}
            else:
                monitors = sct.monitors
                idx = min(max(1, self.monitor_index), len(monitors) - 1)
                box = monitors[idx]

            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                raw = np.array(sct.grab(box))
                bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                if self.resize_width and bgr.shape[1] > self.resize_width:
                    scale = self.resize_width / bgr.shape[1]
                    bgr = cv2.resize(
                        bgr,
                        (self.resize_width, int(bgr.shape[0] * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                frame_idx += 1
                yield CapturedFrame(
                    image=bgr,
                    timestamp_s=loop_start - t0,
                    frame_index=frame_idx,
                    source="window:mss",
                )
                elapsed = time.monotonic() - loop_start
                sleep_s = max(0.0, interval - elapsed)
                if sleep_s > 0:
                    self._stop_event.wait(sleep_s)
