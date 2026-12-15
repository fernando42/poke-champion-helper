"""Base abstractions for pluggable frame capture sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(slots=True)
class CapturedFrame:
    """Single BGR video frame captured from any source."""

    image: np.ndarray  # HxWx3 uint8 BGR
    timestamp_s: float
    frame_index: int
    source: str

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


class FrameSource(ABC):
    """Abstract interface for live or offline frame providers."""

    @abstractmethod
    def start(self) -> None:
        """Initialize the underlying capture stream."""

    @abstractmethod
    def stop(self) -> None:
        """Gracefully tear down resources."""

    @abstractmethod
    def frames(self) -> Iterator[CapturedFrame]:
        """Yield sampled BGR frames until stopped or stream ends."""

    def __enter__(self) -> "FrameSource":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
