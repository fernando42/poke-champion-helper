"""Normalized ROI profile loader, saver, and cropping utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class RoiProfile:
    """Normalized [x1, y1, x2, y2] ROI profile loaded from YAML."""

    name: str
    description: str
    format: str
    language: str
    aspect_ratio: float
    rois: dict[str, Any] = field(default_factory=dict)

    def get_box(self, key: str) -> tuple[float, float, float, float]:
        val = self.rois[key]
        return (float(val[0]), float(val[1]), float(val[2]), float(val[3]))

    def get_box_list(self, key: str) -> list[tuple[float, float, float, float]]:
        return [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in self.rois[key]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "format": self.format,
            "language": self.language,
            "aspect_ratio": self.aspect_ratio,
            "rois": self.rois,
        }


def default_roi_profile_path() -> Path:
    """Return path to default Singles 20:9 zh-Hant ROI profile."""
    # Check workspace configs/ first, fallback relative to package
    cwd_candidate = Path.cwd() / "configs" / "roi_profiles" / "singles_20_9_zh_hant.yaml"
    if cwd_candidate.exists():
        return cwd_candidate
    return Path(__file__).resolve().parents[3] / "configs" / "roi_profiles" / "singles_20_9_zh_hant.yaml"


def load_roi_profile(path: str | Path | None = None) -> RoiProfile:
    p = Path(path) if path else default_roi_profile_path()
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return RoiProfile(
        name=data["name"],
        description=data.get("description", ""),
        format=data.get("format", "singles"),
        language=data.get("language", "zh-Hant"),
        aspect_ratio=float(data.get("aspect_ratio", 2.222)),
        rois=dict(data.get("rois", {})),
    )


def save_roi_profile(profile: RoiProfile, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(profile.to_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def crop_norm(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Crop an HxWx3 BGR image using normalized coordinates [x1, y1, x2, y2]."""
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(round(box[0] * w))))
    y1 = max(0, min(h - 1, int(round(box[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(box[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(box[3] * h))))
    return image[y1:y2, x1:x2]
