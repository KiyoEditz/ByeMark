"""Visual / reference-image similarity detector.

Supports two complementary similarity mechanisms:
1. Multi-scale edge/gradient Normalized Cross-Correlation (NCC): fast, zero-hallucination,
   invariant to background color and watermark semi-transparency.
2. OWLv2 One-Shot Image-Guided Object Detection (google/owlv2-base-patch16-ensemble):
   deep semantic visual similarity robust to color/style/scale variation.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from byemark.types import BBox


def _edge_gradient(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag = cv2.GaussianBlur(mag, (3, 3), 0)
    return mag


def match_reference_edge_ncc(
    frame_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    threshold: float = 0.42,
    scales: tuple[float, ...] = (0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5),
    max_matches: int = 5,
) -> list[BBox]:
    """Multi-scale edge-gradient NCC template matching (handles semi-transparent logos)."""
    fh, fw = frame_rgb.shape[:2]
    rh, rw = ref_rgb.shape[:2]

    frame_edge = _edge_gradient(frame_rgb)
    frame_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    ref_edge_base = _edge_gradient(ref_rgb)
    ref_gray_base = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    raw_hits: list[BBox] = []

    for s in scales:
        tw = int(round(rw * s))
        th = int(round(rh * s))
        if tw < 12 or th < 10 or tw >= fw or th >= fh:
            continue

        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
        t_edge = cv2.resize(ref_edge_base, (tw, th), interpolation=interp)
        t_gray = cv2.resize(ref_gray_base, (tw, th), interpolation=interp)

        res_edge = cv2.matchTemplate(frame_edge, t_edge, cv2.TM_CCOEFF_NORMED)
        res_gray = cv2.matchTemplate(frame_gray, t_gray, cv2.TM_CCOEFF_NORMED)
        # Edge NCC dominates because semi-transparent overlays shift luminance over varied backgrounds
        combined = 0.72 * res_edge + 0.28 * np.maximum(0.0, res_gray)

        # Find local peaks above threshold
        work = combined.copy()
        for _ in range(max_matches):
            _, max_val, _, max_loc = cv2.minMaxLoc(work)
            if max_val < threshold:
                break
            x1, y1 = int(max_loc[0]), int(max_loc[1])
            raw_hits.append(
                BBox(
                    x1=x1,
                    y1=y1,
                    x2=x1 + tw,
                    y2=y1 + th,
                    score=float(max_val),
                    label="ref_match",
                    source="edge_ncc",
                ).clamp(fw, fh)
            )
            # Suppress neighborhood to find additional occurrences (e.g. tiled/repeated logos)
            sx1 = max(0, x1 - tw // 2)
            sy1 = max(0, y1 - th // 2)
            sx2 = min(work.shape[1], x1 + tw // 2)
            sy2 = min(work.shape[0], y1 + th // 2)
            work[sy1:sy2, sx1:sx2] = -1.0

    return _nms_boxes(raw_hits, iou_thresh=0.35)[:max_matches]


def match_reference_owlv2(
    frame_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    owlv2_bundle: tuple[Any, Any, str] | None,
    threshold: float = 0.65,
    max_matches: int = 5,
) -> list[BBox]:
    """One-shot image-guided similarity detection using OWLv2."""
    if owlv2_bundle is None:
        return []
    import torch

    processor, model, device = owlv2_bundle
    fh, fw = frame_rgb.shape[:2]
    pil_frame = Image.fromarray(frame_rgb)
    pil_ref = Image.fromarray(ref_rgb)

    inputs = processor(images=pil_frame, query_images=pil_ref, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.image_guided_detection(**inputs)

    target_sizes = torch.tensor([[fh, fw]], device=device)
    results = processor.post_process_image_guided_detection(
        outputs=outputs,
        threshold=threshold,
        nms_threshold=0.35,
        target_sizes=target_sizes,
    )[0]

    boxes: list[BBox] = []
    for box, score in zip(results["boxes"].cpu().tolist(), results["scores"].cpu().tolist()):
        x1, y1, x2, y2 = box
        b = BBox(
            x1=int(round(x1)),
            y1=int(round(y1)),
            x2=int(round(x2)),
            y2=int(round(y2)),
            score=float(score),
            label="ref_visual_sim",
            source="owlv2_image",
        ).clamp(fw, fh)
        # Filter out absurdly huge full-frame boxes
        if b.area > 0 and b.area < (fw * fh * 0.5):
            boxes.append(b)

    boxes.sort(key=lambda b: b.score, reverse=True)
    return boxes[:max_matches]


def _nms_boxes(boxes: list[BBox], iou_thresh: float = 0.35) -> list[BBox]:
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[BBox] = []
    for cand in ordered:
        if all(cand.iou(k) < iou_thresh for k in kept):
            kept.append(cand)
    return kept
