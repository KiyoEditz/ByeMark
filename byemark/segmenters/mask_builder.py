"""Stage 2: Pixel-precise watermark mask builder (SAM 2 / SAM + Stroke-Aware Refinement)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from byemark.detectors.temporal import compute_temporal_edge_map
from byemark.types import BBox, MaskMode


class MaskBuilder:
    """Produces exact binary masks (0/255) for detected watermark boxes."""

    def __init__(self, device: str = "auto") -> None:
        self._device_pref = device
        self._sam_bundle: tuple[str, Any, Any, str] | None = None
        self._sam_attempted = False

    def _resolve_device(self) -> str:
        if self._device_pref != "auto":
            return self._device_pref
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _get_sam(self) -> tuple[str, Any, Any, str] | None:
        if self._sam_attempted:
            return self._sam_bundle
        self._sam_attempted = True
        device = self._resolve_device()
        # Try SAM 2 via transformers first, fallback to SAM-ViT-Base
        try:
            from transformers import Sam2Model, Sam2Processor

            model_id = "facebook/sam2.1-hiera-small"
            proc = Sam2Processor.from_pretrained(model_id)
            model = Sam2Model.from_pretrained(model_id).to(device).eval()
            self._sam_bundle = ("sam2", proc, model, device)
            return self._sam_bundle
        except Exception:
            pass

        try:
            from transformers import SamModel, SamProcessor

            model_id = "facebook/sam-vit-base"
            proc = SamProcessor.from_pretrained(model_id)
            model = SamModel.from_pretrained(model_id).to(device).eval()
            self._sam_bundle = ("sam1", proc, model, device)
            return self._sam_bundle
        except Exception:
            self._sam_bundle = None
            return None

    def build_mask(
        self,
        frames: list[np.ndarray],
        boxes: list[BBox],
        mode: MaskMode = MaskMode.HYBRID,
        dilate_px: int = 5,
        manual_mask_path: Path | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw_mask_u8, dilated_mask_u8), both HxW uint8 with values 0 or 255."""
        if not frames:
            raise ValueError("frames cannot be empty")
        h, w = frames[0].shape[:2]

        # Start from optional user-painted manual mask if provided
        raw_mask = np.zeros((h, w), dtype=np.uint8)
        if manual_mask_path is not None and Path(manual_mask_path).exists():
            m = Image.open(manual_mask_path).convert("L").resize((w, h), Image.NEAREST)
            raw_mask = np.maximum(raw_mask, (np.array(m) > 127).astype(np.uint8) * 255)

        if boxes:
            # Median composite frame suppresses moving background behind static video watermarks
            rep = (
                np.median(np.stack(frames[: min(12, len(frames))], axis=0), axis=0).astype(np.uint8)
                if len(frames) > 1
                else frames[0]
            )
            temporal_edge = compute_temporal_edge_map(frames)[0] if len(frames) > 1 else None

            for box in boxes:
                b = box.clamp(w, h)
                if b.area <= 0:
                    continue

                if mode == MaskMode.BBOX:
                    raw_mask[b.y1 : b.y2, b.x1 : b.x2] = 255
                    continue

                stroke_m = _extract_stroke_mask(rep, b, temporal_edge)

                if mode == MaskMode.STROKE:
                    raw_mask = np.maximum(raw_mask, stroke_m)
                    continue

                sam_m = self._segment_box_sam(rep, b)

                if mode == MaskMode.SAM:
                    chosen = sam_m if sam_m is not None else stroke_m
                    raw_mask = np.maximum(raw_mask, chosen)
                else:
                    # HYBRID: union stroke mask with SAM mask only when SAM did not flood the background
                    box_mask = stroke_m.copy()
                    if sam_m is not None:
                        sam_fill = float((sam_m[b.y1 : b.y2, b.x1 : b.x2] > 0).mean())
                        if 0.03 <= sam_fill <= 0.78:
                            box_mask = np.maximum(box_mask, sam_m)
                    # Safety net: if extraction was too sparse (<2% of box), fill tight inner box
                    if float((box_mask[b.y1 : b.y2, b.x1 : b.x2] > 0).mean()) < 0.02:
                        box_mask[b.y1 : b.y2, b.x1 : b.x2] = 255
                    raw_mask = np.maximum(raw_mask, box_mask)

        dilated_mask = dilate_mask_elliptical(raw_mask, dilate_px)
        return raw_mask, dilated_mask

    def _segment_box_sam(self, rgb: np.ndarray, box: BBox) -> np.ndarray | None:
        bundle = self._get_sam()
        if bundle is None:
            return None
        import torch

        kind, processor, model, device = bundle
        h, w = rgb.shape[:2]
        pil_img = Image.fromarray(rgb)
        input_boxes = [[[float(box.x1), float(box.y1), float(box.x2), float(box.y2)]]]

        try:
            inputs = processor(images=pil_img, input_boxes=input_boxes, return_tensors="pt")
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)

            if kind == "sam2":
                masks = processor.post_process_masks(
                    outputs.pred_masks.cpu(),
                    inputs["original_sizes"].cpu(),
                )[0]
                scores = outputs.iou_scores.cpu().squeeze()
            else:
                masks = processor.image_processor.post_process_masks(
                    outputs.pred_masks.cpu(),
                    inputs["original_sizes"].cpu(),
                    inputs["reshaped_input_sizes"].cpu(),
                )[0]
                scores = outputs.iou_scores.cpu().squeeze()

            # Pick the mask with best IoU score that isn't a full-box background flood
            arr = masks.squeeze(0).numpy()  # (num_masks, H, W)
            if arr.ndim == 2:
                arr = arr[None, :, :]
            score_list = scores.tolist() if hasattr(scores, "tolist") else [1.0]
            if isinstance(score_list, float):
                score_list = [score_list]

            best_m = None
            best_s = -1.0
            for idx in range(arr.shape[0]):
                m = (arr[idx] > 0).astype(np.uint8) * 255
                # Clip to slightly padded box so SAM never leaks across the entire frame
                clipped = np.zeros((h, w), dtype=np.uint8)
                pb = box.expand(4, 4, w, h)
                clipped[pb.y1 : pb.y2, pb.x1 : pb.x2] = m[pb.y1 : pb.y2, pb.x1 : pb.x2]
                fill = float((clipped[box.y1 : box.y2, box.x1 : box.x2] > 0).mean())
                sc = float(score_list[idx]) if idx < len(score_list) else 0.5
                if 0.03 <= fill <= 0.80 and sc > best_s:
                    best_s = sc
                    best_m = clipped
            return best_m
        except Exception:
            return None


def _extract_stroke_mask(
    rep_rgb: np.ndarray,
    box: BBox,
    temporal_edge: np.ndarray | None = None,
) -> np.ndarray:
    """Extract razor-sharp foreground strokes (text/logo/shadow) inside a watermark box."""
    h, w = rep_rgb.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)

    # Pad slightly for accurate local background estimation
    pad = 14
    pb = box.expand(pad, pad, w, h)
    crop = rep_rgb[pb.y1 : pb.y2, pb.x1 : pb.x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Estimate smooth local background using large Gaussian + median filter
    bg_k = max(15, (min(box.width, box.height) // 2) * 2 + 1)
    bg_k = min(bg_k, 41)
    bg = cv2.GaussianBlur(gray, (bg_k, bg_k), 0)
    diff = np.abs(gray - bg)

    # Also compute Sobel gradient magnitude to capture semi-transparent edges & drop shadows
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    # Restrict statistics to the detected bbox region inside the padded crop
    rx1, ry1 = box.x1 - pb.x1, box.y1 - pb.y1
    rx2, ry2 = box.x2 - pb.x1, box.y2 - pb.y1
    roi_diff = diff[ry1:ry2, rx1:rx2]
    roi_grad = grad[ry1:ry2, rx1:rx2]

    # Adaptive thresholds based on local distribution (handles faint semi-transparent text!)
    diff_thr = max(7.5, float(np.percentile(roi_diff, 65)) * 1.15)
    grad_thr = max(16.0, float(np.percentile(roi_grad, 72)) * 1.10)

    stroke_roi = ((roi_diff >= diff_thr) | (roi_grad >= grad_thr)).astype(np.uint8) * 255

    # Fuse persistent temporal edge signal if video frames were provided
    if temporal_edge is not None:
        te_roi = temporal_edge[box.y1 : box.y2, box.x1 : box.x2]
        te_mx = float(np.percentile(te_roi, 98)) if te_roi.size > 0 else 0.0
        if te_mx > 1e-4:
            te_mask = ((te_roi / te_mx) >= 0.18).astype(np.uint8) * 255
            stroke_roi = np.maximum(stroke_roi, te_mask)

    # Close tiny gaps inside thin letter strokes (e.g. anti-aliased CJK strokes)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    stroke_roi = cv2.morphologyEx(stroke_roi, cv2.MORPH_CLOSE, k_close)
    # Remove single-pixel speckle noise
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(stroke_roi, connectivity=8)
    cleaned = np.zeros_like(stroke_roi)
    for i in range(1, num_l):
        if stats[i, cv2.CC_STAT_AREA] >= 4:
            cleaned[labels == i] = 255

    out[box.y1 : box.y2, box.x1 : box.x2] = cleaned
    return out


def dilate_mask_elliptical(mask: np.ndarray, dilate_px: int) -> np.ndarray:
    """Expand binary mask smoothly using an elliptical kernel to cover faint shadows/halos."""
    if dilate_px <= 0:
        return (mask > 127).astype(np.uint8) * 255
    k = 2 * int(dilate_px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate((mask > 127).astype(np.uint8) * 255, kernel, iterations=1)


def create_feather_alpha(mask: np.ndarray, feather_px: int = 3) -> np.ndarray:
    """Create a smooth float32 [0, 1] compositing alpha mask that keeps exterior strictly 0.0."""
    binary = (mask > 127).astype(np.float32)
    if feather_px <= 0:
        return binary
    # Expand slightly for soft edge transition, keeping core strictly 1.0
    k = 2 * int(feather_px) + 1
    dil = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)
    blurred = cv2.GaussianBlur(dil, (k, k), sigmaX=max(0.8, feather_px * 0.6))
    # Guarantee full replacement inside the dilated mask core
    return np.clip(np.maximum(binary, blurred), 0.0, 1.0)
