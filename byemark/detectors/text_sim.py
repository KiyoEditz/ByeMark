"""Text-prompt similarity detector combining OCR string similarity + OWLv2 semantic similarity.

This allows the user to pass EITHER:
- Literal watermark text (e.g., "bilibili", "婉O呐", "@username") -> matched via RapidOCR + fuzzy similarity
- Semantic visual descriptions (e.g., "white text watermark", "top left logo") -> matched via OWLv2
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

import numpy as np
from PIL import Image

from byemark.types import BBox


def _string_similarity(query: str, detected: str) -> float:
    q = query.strip().lower()
    d = detected.strip().lower()
    if not q or not d:
        return 0.0
    if q in d or d in q:
        overlap = min(len(q), len(d)) / max(len(q), len(d))
        return 0.72 + 0.28 * overlap
    # Token-level max similarity + full sequence similarity
    full = SequenceMatcher(None, q, d).ratio()
    tokens = [t for t in q.replace(",", " ").split() if len(t) >= 2]
    token_best = 0.0
    for tok in tokens:
        if tok in d:
            token_best = max(token_best, 0.85)
        else:
            token_best = max(token_best, SequenceMatcher(None, tok, d).ratio())
    return max(full, token_best)


def detect_text_ocr_similarity(
    frame_rgb: np.ndarray,
    query_text: str,
    ocr_engine: Any | None,
    min_similarity: float = 0.48,
) -> list[BBox]:
    """Match detected on-screen text against user's text query using string similarity."""
    if ocr_engine is None:
        return []

    fh, fw = frame_rgb.shape[:2]
    try:
        result, _ = ocr_engine(frame_rgb)
    except Exception:
        return []
    if not result:
        return []

    boxes: list[BBox] = []
    q_clean = query_text.strip()
    match_all_text = not q_clean

    for item in result:
        poly, text, ocr_conf = item[0], str(item[1]), float(item[2])
        xs = [int(round(pt[0])) for pt in poly]
        ys = [int(round(pt[1])) for pt in poly]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)

        if match_all_text:
            sim = ocr_conf
        else:
            sim = _string_similarity(q_clean, text)
            if sim < min_similarity:
                continue

        boxes.append(
            BBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                score=float(min(0.99, sim * (0.7 + 0.3 * ocr_conf))),
                label=f"ocr:{text}",
                source="rapidocr",
            ).clamp(fw, fh)
        )

    boxes.sort(key=lambda b: b.score, reverse=True)
    return boxes


def detect_text_owlv2(
    frame_rgb: np.ndarray,
    prompts: list[str],
    owlv2_bundle: tuple[Any, Any, str] | None,
    threshold: float = 0.14,
) -> list[BBox]:
    """Open-vocabulary text-image similarity detection using OWLv2."""
    if owlv2_bundle is None or not prompts:
        return []
    import torch

    processor, model, device = owlv2_bundle
    fh, fw = frame_rgb.shape[:2]
    pil_frame = Image.fromarray(frame_rgb)

    inputs = processor(text=[prompts], images=pil_frame, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([[fh, fw]], device=device)
    if hasattr(processor, "post_process_grounded_object_detection"):
        results = processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=threshold,
        )[0]
    else:
        results = processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=threshold,
        )[0]

    boxes: list[BBox] = []
    for box, score, label_idx in zip(
        results["boxes"].cpu().tolist(),
        results["scores"].cpu().tolist(),
        results["labels"].cpu().tolist(),
    ):
        x1, y1, x2, y2 = box
        lbl = prompts[int(label_idx)] if isinstance(label_idx, int) and label_idx < len(prompts) else str(label_idx)
        b = BBox(
            x1=int(round(x1)),
            y1=int(round(y1)),
            x2=int(round(x2)),
            y2=int(round(y2)),
            score=float(score),
            label=lbl,
            source="owlv2_text",
        ).clamp(fw, fh)
        if b.area > 0 and b.area < (fw * fh * 0.45):
            boxes.append(b)

    boxes.sort(key=lambda b: b.score, reverse=True)
    return boxes
