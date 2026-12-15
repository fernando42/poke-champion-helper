"""Offline replay frame source supporting raw .h264 segments, .mp4 videos, and image folders."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import av
import cv2

from poke_helper.capture.base import CapturedFrame, FrameSource


class ReplayCapture(FrameSource):
    """Deterministic offline frame source for development, debugging, and regression tests."""

    def __init__(
        self,
        paths: list[str | Path] | str | Path,
        sample_fps: float = 2.0,
        assumed_source_fps: float = 30.0,
    ) -> None:
        if isinstance(paths, (str, Path)):
            p = Path(paths)
            if p.is_dir():
                h264s = sorted(p.glob("*.h264"))
                mp4s = sorted(p.glob("*.mp4"))
                imgs = sorted(
                    list(p.glob("*.png")) + list(p.glob("*.jpg")) + list(p.glob("*.jpeg"))
                )
                self.paths = h264s or mp4s or imgs
            else:
                self.paths = [p]
        else:
            self.paths = [Path(x) for x in paths]
        self.sample_fps = max(0.2, sample_fps)
        self.assumed_source_fps = max(1.0, assumed_source_fps)
        self._stopped = False

    def start(self) -> None:
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def frames(self) -> Iterator[CapturedFrame]:
        step = max(1, int(round(self.assumed_source_fps / self.sample_fps)))
        global_idx = 0
        elapsed_s = 0.0

        for path in self.paths:
            if self._stopped:
                break
            if not path.exists() or path.stat().st_size < 100:
                continue
            suffix = path.suffix.lower()
            if suffix in {".png", ".jpg", ".jpeg", ".bmp"}:
                img = cv2.imread(str(path))
                if img is None:
                    continue
                global_idx += 1
                yield CapturedFrame(
                    image=img,
                    timestamp_s=elapsed_s,
                    frame_index=global_idx,
                    source=f"image:{path.name}",
                )
                elapsed_s += 1.0 / self.sample_fps
            else:
                fmt = "h264" if suffix == ".h264" else None
                container = av.open(str(path), format=fmt)
                stream = container.streams.video[0]
                local_n = 0
                for av_frame in container.decode(stream):
                    if self._stopped:
                        break
                    local_n += 1
                    if local_n % step != 1:
                        continue
                    global_idx += 1
                    bgr = av_frame.to_ndarray(format="bgr24")
                    yield CapturedFrame(
                        image=bgr,
                        timestamp_s=elapsed_s,
                        frame_index=global_idx,
                        source=f"replay:{path.name}",
                    )
                    elapsed_s += step / self.assumed_source_fps
                container.close()
