"""Core data structures for the ByeMark watermark removal pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class MediaKind(str, Enum):
    IMAGE = "image"
    ANIMATED = "animated"
    VIDEO = "video"


class DetectionMode(str, Enum):
    AUTO = "auto"
    TEXT = "text"
    IMAGE = "image"
    MANUAL = "manual"


class MaskMode(str, Enum):
    HYBRID = "hybrid"       # Stroke-aware local/temporal + SAM2 union (best for text+logo)
    SAM = "sam"             # SAM/SAM2 box-prompted segmentation
    STROKE = "stroke"       # High-precision stroke/edge extraction inside bbox
    BBOX = "bbox"           # Solid rounded bbox mask (fast fallback)


class InpaintEngine(str, Enum):
    LAMA = "lama"                   # ROI-only Big-LaMa (fast, sharp, lossless outside ROI)
    TEMPORAL_LAMA = "temporal_lama" # ROI-only LaMa + temporal stabilization for videos
    OPENCV = "opencv"               # Lightweight Telea/NS fallback when no GPU/torch


@dataclass
class BBox:
    """Pixel-space bounding box [x1, y1, x2, y2]."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0
    label: str = "watermark"
    source: str = "detector"

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def clamp(self, img_w: int, img_h: int) -> "BBox":
        x1 = max(0, min(int(round(self.x1)), img_w - 1))
        y1 = max(0, min(int(round(self.y1)), img_h - 1))
        x2 = max(x1 + 1, min(int(round(self.x2)), img_w))
        y2 = max(y1 + 1, min(int(round(self.y2)), img_h))
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2, score=self.score, label=self.label, source=self.source)

    def expand(self, pad_x: int, pad_y: int, img_w: int, img_h: int) -> "BBox":
        return BBox(
            x1=self.x1 - pad_x,
            y1=self.y1 - pad_y,
            x2=self.x2 + pad_x,
            y2=self.y2 + pad_y,
            score=self.score,
            label=self.label,
            source=self.source,
        ).clamp(img_w, img_h)

    def iou(self, other: "BBox") -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        union = self.area + other.area - inter
        return inter / max(1, union)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "width": int(self.width),
            "height": int(self.height),
            "score": round(float(self.score), 4),
            "label": self.label,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BBox":
        return cls(
            x1=int(data["x1"]),
            y1=int(data["y1"]),
            x2=int(data["x2"]),
            y2=int(data["y2"]),
            score=float(data.get("score", 1.0)),
            label=str(data.get("label", "manual")),
            source=str(data.get("source", "manual")),
        )


@dataclass
class MediaInfo:
    path: Path
    kind: MediaKind
    width: int
    height: int
    fps: float = 0.0
    frame_count: int = 1
    duration_sec: float = 0.0
    has_audio: bool = False
    codec: str = ""
    file_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.path.name,
            "kind": self.kind.value,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 3),
            "has_audio": self.has_audio,
            "codec": self.codec,
            "file_size": self.file_size,
        }


@dataclass
class DetectionResult:
    boxes: list[BBox] = field(default_factory=list)
    mode: DetectionMode = DetectionMode.AUTO
    is_static: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "boxes": [b.to_dict() for b in self.boxes],
            "mode": self.mode.value,
            "is_static": self.is_static,
            "notes": self.notes,
        }


@dataclass
class PipelineConfig:
    mode: DetectionMode = DetectionMode.AUTO
    text_prompt: str = ""
    reference_image_path: Path | None = None
    manual_boxes: list[BBox] = field(default_factory=list)
    manual_mask_path: Path | None = None
    mask_mode: MaskMode = MaskMode.HYBRID
    engine: InpaintEngine = InpaintEngine.TEMPORAL_LAMA
    dilate_px: int = 5
    feather_px: int = 3
    similarity_threshold: float = 0.25
    roi_context_scale: float = 2.4
    sample_frames: int = 16
    save_debug: bool = True
    device: str = "auto"


@dataclass
class PipelineResult:
    input_info: MediaInfo
    output_path: Path
    detection: DetectionResult
    mask_coverage_pct: float
    elapsed_sec: float
    debug_files: dict[str, Path] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": self.input_info.to_dict(),
            "output_path": str(self.output_path),
            "detection": self.detection.to_dict(),
            "mask_coverage_pct": round(self.mask_coverage_pct, 4),
            "elapsed_sec": round(self.elapsed_sec, 2),
            "debug_files": {k: str(v) for k, v in self.debug_files.items()},
        }
