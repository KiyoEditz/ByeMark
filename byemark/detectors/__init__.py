"""Unified similarity-based watermark detector supporting Auto, Text, Image, and Manual modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from byemark.detectors.temporal import detect_temporal_static_candidates
from byemark.detectors.text_sim import detect_text_ocr_similarity, detect_text_owlv2
from byemark.detectors.visual_sim import match_reference_edge_ncc, match_reference_owlv2
from byemark.media import load_image_rgb
from byemark.types import BBox, DetectionMode, DetectionResult

AUTO_TEXT_PROMPTS = [
    "watermark",
    "white text logo watermark",
    "bilibili logo watermark",
    "corner brand logo",
    "text watermark overlay",
]

# Common platform keywords that appear in corner watermarks
COMMON_WATERMARK_KEYWORDS = [
    "bilibili",
    "tiktok",
    "douyin",
    "youtube",
    "capcut",
    "shutterstock",
    "getty",
    "istock",
    "watermark",
    "weibo",
    "xiaohongshu",
]


class SimilarityDetector:
    """Lazy-loading multimodal similarity detector (OWLv2 + RapidOCR + Edge NCC + Temporal)."""

    def __init__(self, device: str = "auto") -> None:
        self._device_pref = device
        self._owlv2: tuple[Any, Any, str] | None = None
        self._owlv2_attempted = False
        self._ocr: Any | None = None
        self._ocr_attempted = False

    def _resolve_device(self) -> str:
        if self._device_pref != "auto":
            return self._device_pref
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _get_owlv2(self) -> tuple[Any, Any, str] | None:
        if self._owlv2_attempted:
            return self._owlv2
        self._owlv2_attempted = True
        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            device = self._resolve_device()
            model_id = "google/owlv2-base-patch16-ensemble"
            processor = Owlv2Processor.from_pretrained(model_id)
            model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()
            self._owlv2 = (processor, model, device)
        except Exception:
            self._owlv2 = None
        return self._owlv2

    def _get_ocr(self) -> Any | None:
        if self._ocr_attempted:
            return self._ocr
        self._ocr_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR()
        except Exception:
            self._ocr = None
        return self._ocr

    def detect(
        self,
        frames: list[np.ndarray],
        mode: DetectionMode = DetectionMode.AUTO,
        text_prompt: str = "",
        reference_image_path: Path | None = None,
        manual_boxes: list[BBox] | None = None,
        similarity_threshold: float = 0.25,
    ) -> DetectionResult:
        if not frames:
            return DetectionResult(boxes=[], mode=mode, notes=["No frames supplied"])

        h, w = frames[0].shape[:2]
        rep_frame = frames[len(frames) // 2]
        notes: list[str] = []

        if mode == DetectionMode.MANUAL:
            clamped = [b.clamp(w, h) for b in (manual_boxes or []) if b.area > 4]
            return DetectionResult(boxes=clamped, mode=mode, is_static=True, notes=["Manual boxes"])

        if mode == DetectionMode.IMAGE:
            if reference_image_path is None or not Path(reference_image_path).exists():
                raise ValueError("Reference image path is required for image similarity mode")
            ref_rgb, _ = load_image_rgb(reference_image_path)
            ncc_thresh = max(0.32, min(0.75, similarity_threshold + 0.15))
            boxes = match_reference_edge_ncc(rep_frame, ref_rgb, threshold=ncc_thresh)
            notes.append(f"edge_ncc: {len(boxes)} hit(s)")

            if not boxes or boxes[0].score < 0.55:
                owl_boxes = match_reference_owlv2(
                    rep_frame,
                    ref_rgb,
                    self._get_owlv2(),
                    threshold=max(0.55, similarity_threshold + 0.35),
                )
                notes.append(f"owlv2_image: {len(owl_boxes)} hit(s)")
                boxes = _merge_and_dedup(boxes + owl_boxes, w, h, merge_gap_x=0, merge_gap_y=0)

            # If video, cross-verify across sampled frames & expand to capture companion text if static
            if len(frames) > 1 and boxes:
                static_cands = detect_temporal_static_candidates(frames)
                boxes = _snap_to_static_cluster(boxes, static_cands, w, h)
                notes.append("snapped to temporal static cluster")

            return DetectionResult(boxes=boxes, mode=mode, is_static=True, notes=notes)

        if mode == DetectionMode.TEXT:
            query = text_prompt.strip()
            if not query:
                raise ValueError("Text prompt is required for text similarity mode")

            # 1) Direct OCR text-similarity (fast & exact for literal strings like "bilibili", "婉O呐")
            ocr_hits = detect_text_ocr_similarity(
                rep_frame, query, self._get_ocr(), min_similarity=max(0.42, similarity_threshold + 0.15)
            )
            notes.append(f"ocr_sim: {len(ocr_hits)} hit(s)")

            # 2) Semantic OWLv2 text-image similarity
            prompts = [query]
            if "watermark" not in query.lower() and "logo" not in query.lower():
                prompts.append(f"{query} watermark")
                prompts.append(f"{query} logo")
            owl_hits = detect_text_owlv2(
                rep_frame,
                prompts,
                self._get_owlv2(),
                threshold=max(0.10, similarity_threshold * 0.6),
            )
            notes.append(f"owlv2_text: {len(owl_hits)} hit(s)")

            combined = _merge_and_dedup(
                ocr_hits + owl_hits,
                w,
                h,
                merge_gap_x=max(24, int(w * 0.045)),
                merge_gap_y=max(12, int(h * 0.018)),
            )

            # If video & we got a text hit (e.g. "bilibili"), snap to full static watermark cluster
            # so adjacent uploader text like "婉O呐" next to "bilibili" is also captured cleanly!
            if len(frames) > 1 and combined:
                static_cands = detect_temporal_static_candidates(frames)
                combined = _snap_to_static_cluster(combined, static_cands, w, h)
                notes.append("aligned with temporal static watermark cluster")

            # Expand slightly so strokes + drop shadows aren't clipped
            combined = [b.expand(6, 6, w, h) for b in combined]
            return DetectionResult(boxes=combined, mode=mode, is_static=True, notes=notes)

        # AUTO mode: fuse Temporal Static Consistency (for videos/GIFs) + OCR + OWLv2
        static_cands = detect_temporal_static_candidates(frames) if len(frames) > 1 else []
        ocr_all = detect_text_ocr_similarity(rep_frame, "", self._get_ocr(), min_similarity=0.35)
        owl_auto = detect_text_owlv2(
            rep_frame,
            AUTO_TEXT_PROMPTS,
            self._get_owlv2(),
            threshold=max(0.11, similarity_threshold * 0.55),
        )
        notes.append(
            f"auto candidates -> temporal:{len(static_cands)}, ocr:{len(ocr_all)}, owlv2:{len(owl_auto)}"
        )

        # Fuse evidence: candidates supported by >=2 signals (e.g. static + OCR or static + OWLv2)
        # jump to top confidence; static architectural lines without text/logo support drop out.
        fused = _fuse_auto_candidates(static_cands, ocr_all, owl_auto, w, h)
        if not fused and static_cands:
            # Fallback to highest-scoring corner temporal candidate
            fused = [static_cands[0]]
            notes.append("fallback to top corner temporal candidate")
        elif not fused and owl_auto:
            fused = [owl_auto[0]]
            notes.append("fallback to top owlv2 candidate")

        fused = [b.expand(6, 6, w, h) for b in fused]
        return DetectionResult(boxes=fused, mode=mode, is_static=True, notes=notes)


def _boxes_near(a: BBox, b: BBox, gap_x: int, gap_y: int) -> bool:
    return not (
        a.x2 + gap_x < b.x1
        or b.x2 + gap_x < a.x1
        or a.y2 + gap_y < b.y1
        or b.y2 + gap_y < a.y1
    )


def _merge_and_dedup(
    boxes: list[BBox],
    img_w: int,
    img_h: int,
    merge_gap_x: int = 24,
    merge_gap_y: int = 12,
) -> list[BBox]:
    if not boxes:
        return []
    clusters: list[BBox] = []
    for box in sorted(boxes, key=lambda b: b.score, reverse=True):
        merged = False
        for i, existing in enumerate(clusters):
            if existing.iou(box) > 0.15 or (
                (merge_gap_x > 0 or merge_gap_y > 0)
                and _boxes_near(existing, box, merge_gap_x, merge_gap_y)
            ):
                clusters[i] = BBox(
                    x1=min(existing.x1, box.x1),
                    y1=min(existing.y1, box.y1),
                    x2=max(existing.x2, box.x2),
                    y2=max(existing.y2, box.y2),
                    score=max(existing.score, box.score),
                    label=existing.label if existing.score >= box.score else box.label,
                    source=f"{existing.source}+{box.source}" if box.source not in existing.source else existing.source,
                ).clamp(img_w, img_h)
                merged = True
                break
        if not merged:
            clusters.append(box.clamp(img_w, img_h))
    clusters.sort(key=lambda b: b.score, reverse=True)
    return clusters


def _snap_to_static_cluster(
    hits: list[BBox],
    static_cands: list[BBox],
    img_w: int,
    img_h: int,
) -> list[BBox]:
    """If a hit overlaps/sits next to a static video watermark cluster, union them."""
    if not static_cands:
        return hits
    out: list[BBox] = []
    gap_x = max(18, int(img_w * 0.03))
    gap_y = max(12, int(img_h * 0.02))
    for h in hits:
        best = h
        for sc in static_cands:
            if h.iou(sc) > 0.05 or _boxes_near(h, sc, gap_x, gap_y):
                best = BBox(
                    x1=min(best.x1, sc.x1),
                    y1=min(best.y1, sc.y1),
                    x2=max(best.x2, sc.x2),
                    y2=max(best.y2, sc.y2),
                    score=max(best.score, sc.score),
                    label=best.label,
                    source=f"{best.source}+temporal",
                ).clamp(img_w, img_h)
        out.append(best)
    return _merge_and_dedup(out, img_w, img_h, merge_gap_x=10, merge_gap_y=8)


def _fuse_auto_candidates(
    static_cands: list[BBox],
    ocr_all: list[BBox],
    owl_auto: list[BBox],
    img_w: int,
    img_h: int,
) -> list[BBox]:
    gap_x = max(24, int(img_w * 0.045))
    gap_y = max(14, int(img_h * 0.02))

    # Filter OCR to perimeter/corner text or known watermark brand names
    ocr_wm: list[BBox] = []
    for ob in ocr_all:
        txt = ob.label.lower()
        is_brand = any(kw in txt for kw in COMMON_WATERMARK_KEYWORDS)
        near_edge = (
            ob.y1 < img_h * 0.22
            or ob.y2 > img_h * 0.78
            or ob.x1 < img_w * 0.22
            or ob.x2 > img_w * 0.78
        )
        if is_brand or near_edge:
            bonus = 0.25 if is_brand else 0.0
            ocr_wm.append(
                BBox(
                    x1=ob.x1,
                    y1=ob.y1,
                    x2=ob.x2,
                    y2=ob.y2,
                    score=min(0.99, ob.score + bonus),
                    label=ob.label,
                    source=ob.source,
                )
            )

    # Merge nearby OCR fragments (e.g. "婉O呐" + "bilibili")
    ocr_merged = _merge_and_dedup(ocr_wm, img_w, img_h, merge_gap_x=gap_x, merge_gap_y=gap_y)

    # Score fused pools
    pool: list[BBox] = []
    if static_cands:
        for sc in static_cands:
            support = 0
            merged_box = sc
            for ob in ocr_merged:
                if sc.iou(ob) > 0.05 or _boxes_near(sc, ob, gap_x, gap_y):
                    support += 2
                    merged_box = BBox(
                        x1=min(merged_box.x1, ob.x1),
                        y1=min(merged_box.y1, ob.y1),
                        x2=max(merged_box.x2, ob.x2),
                        y2=max(merged_box.y2, ob.y2),
                        score=min(0.99, max(merged_box.score, ob.score) + 0.15),
                        label=ob.label,
                        source="temporal+ocr",
                    ).clamp(img_w, img_h)
            for wb in owl_auto:
                if sc.iou(wb) > 0.08 or _boxes_near(sc, wb, gap_x, gap_y):
                    support += 1
                    merged_box = BBox(
                        x1=min(merged_box.x1, wb.x1),
                        y1=min(merged_box.y1, wb.y1),
                        x2=max(merged_box.x2, wb.x2),
                        y2=max(merged_box.y2, wb.y2),
                        score=min(0.99, max(merged_box.score, wb.score) + 0.12),
                        label=merged_box.label,
                        source=f"{merged_box.source}+owlv2",
                    ).clamp(img_w, img_h)
            if support > 0:
                pool.append(merged_box)

    # Also include high-confidence OCR brand hits even on single images
    for ob in ocr_merged:
        if any(kw in ob.label.lower() for kw in COMMON_WATERMARK_KEYWORDS) or not static_cands:
            pool.append(ob)

    # For single images without OCR matches, include OWLv2 hits
    if not pool and owl_auto:
        pool.extend(owl_auto[:2])

    return _merge_and_dedup(pool, img_w, img_h, merge_gap_x=gap_x, merge_gap_y=gap_y)[:3]
