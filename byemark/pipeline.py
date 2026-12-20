"""End-to-end ByeMark watermark removal pipeline for images, animated media, and video."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from byemark.detectors import SimilarityDetector
from byemark.inpainters import RoiInpainter, compute_roi_slices
from byemark.media import (
    VideoWriterFFmpeg,
    iter_video_frames,
    load_animated_frames,
    load_image_rgb,
    probe_media,
    sample_keyframes,
    save_animated_frames,
    save_image_rgb,
)
from byemark.segmenters import MaskBuilder, create_feather_alpha
from byemark.types import (
    BBox,
    DetectionResult,
    InpaintEngine,
    MediaInfo,
    MediaKind,
    PipelineConfig,
    PipelineResult,
)

ProgressCallback = Callable[[str, float, str], None]


class ByeMarkPipeline:
    """Chains Stage 1 (Similarity Detection) -> Stage 2 (Pixel Mask) -> Stage 3 (ROI Inpaint)."""

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self.detector = SimilarityDetector(device=device)
        self.mask_builder = MaskBuilder(device=device)
        self._inpainters: dict[InpaintEngine, RoiInpainter] = {}

    def _get_inpainter(self, engine: InpaintEngine) -> RoiInpainter:
        if engine not in self._inpainters:
            self._inpainters[engine] = RoiInpainter(engine=engine, device=self.device)
        return self._inpainters[engine]

    def detect_and_mask(
        self,
        input_path: str | Path,
        config: PipelineConfig,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[MediaInfo, list[np.ndarray], DetectionResult, np.ndarray, np.ndarray]:
        """Run Stage 1 & Stage 2 only (great for interactive preview before full video render)."""
        info = probe_media(input_path)
        if on_progress:
            on_progress("probe", 5.0, f"Loaded {info.kind.value} ({info.width}x{info.height})")

        samples = sample_keyframes(info, max_frames=config.sample_frames)
        if on_progress:
            on_progress("detect", 18.0, f"Running {config.mode.value} similarity detection")

        detection = self.detector.detect(
            frames=samples,
            mode=config.mode,
            text_prompt=config.text_prompt,
            reference_image_path=config.reference_image_path,
            manual_boxes=config.manual_boxes,
            similarity_threshold=config.similarity_threshold,
        )

        if on_progress:
            on_progress("mask", 32.0, f"Building pixel mask for {len(detection.boxes)} region(s)")

        raw_mask, dilated_mask = self.mask_builder.build_mask(
            frames=samples,
            boxes=detection.boxes,
            mode=config.mask_mode,
            dilate_px=config.dilate_px,
            manual_mask_path=config.manual_mask_path,
        )
        return info, samples, detection, raw_mask, dilated_mask

    def process(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: PipelineConfig,
        debug_dir: str | Path | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> PipelineResult:
        t0 = time.perf_counter()
        input_path = Path(input_path)
        output_path = Path(output_path)

        info, samples, detection, raw_mask, dilated_mask = self.detect_and_mask(
            input_path, config, on_progress=on_progress
        )

        mask_pct = float((dilated_mask > 127).mean() * 100.0)
        inpainter = self._get_inpainter(config.engine)
        inpainter.reset_temporal_state()

        rois = compute_roi_slices(dilated_mask, context_scale=config.roi_context_scale)
        feather_alpha = create_feather_alpha(dilated_mask, feather_px=config.feather_px)

        debug_files: dict[str, Path] = {}
        rep_before = samples[len(samples) // 2]
        rep_after: np.ndarray | None = None

        if info.kind == MediaKind.IMAGE:
            if on_progress:
                on_progress("inpaint", 65.0, "Inpainting masked ROI")
            rgb, alpha = load_image_rgb(input_path)
            cleaned = inpainter.inpaint_frame(
                rgb,
                dilated_mask,
                feather_px=config.feather_px,
                context_scale=config.roi_context_scale,
                rois=rois,
                feather_alpha=feather_alpha,
                temporal_blend=0.0,
            )
            save_image_rgb(cleaned, output_path, alpha=alpha)
            rep_before = rgb
            rep_after = cleaned

        elif info.kind == MediaKind.ANIMATED:
            frames, durations, loop = load_animated_frames(input_path)
            cleaned_frames: list[np.ndarray] = []
            total = max(1, len(frames))
            mid = total // 2
            for idx, frame in enumerate(frames):
                c = inpainter.inpaint_frame(
                    frame,
                    dilated_mask,
                    feather_px=config.feather_px,
                    context_scale=config.roi_context_scale,
                    rois=rois,
                    feather_alpha=feather_alpha,
                    temporal_blend=0.35,
                )
                cleaned_frames.append(c)
                if idx == mid:
                    rep_before = frame
                    rep_after = c
                if on_progress and (idx % max(1, total // 25) == 0 or idx == total - 1):
                    pct = 35.0 + 60.0 * ((idx + 1) / total)
                    on_progress("inpaint", pct, f"Frame {idx + 1}/{total}")
            save_animated_frames(cleaned_frames, durations, loop, output_path)

        else:
            # Video streaming pipeline (ROI-only redraw + lossless original audio copy)
            total = max(1, info.frame_count)
            mid = total // 2
            with VideoWriterFFmpeg(
                output_path=output_path,
                width=info.width,
                height=info.height,
                fps=info.fps,
                source_video=input_path,
                has_audio=info.has_audio,
            ) as writer:
                for idx, frame in iter_video_frames(input_path):
                    c = inpainter.inpaint_frame(
                        frame,
                        dilated_mask,
                        feather_px=config.feather_px,
                        context_scale=config.roi_context_scale,
                        rois=rois,
                        feather_alpha=feather_alpha,
                        temporal_blend=0.45,
                    )
                    writer.write(c)
                    if idx == mid or (rep_after is None and idx == 0):
                        rep_before = frame
                        rep_after = c
                    if on_progress and (idx % max(1, total // 40) == 0 or idx == total - 1):
                        pct = 35.0 + 60.0 * (min(idx + 1, total) / total)
                        on_progress("inpaint", pct, f"Frame {idx + 1}/{total}")

        if config.save_debug and debug_dir is not None and rep_after is not None:
            debug_files = _export_debug_artifacts(
                Path(debug_dir),
                rep_before=rep_before,
                rep_after=rep_after,
                boxes=detection.boxes,
                raw_mask=raw_mask,
                dilated_mask=dilated_mask,
            )

        elapsed = time.perf_counter() - t0
        if on_progress:
            on_progress("done", 100.0, f"Completed in {elapsed:.1f}s")

        return PipelineResult(
            input_info=info,
            output_path=output_path,
            detection=detection,
            mask_coverage_pct=mask_pct,
            elapsed_sec=elapsed,
            debug_files=debug_files,
        )


def render_detection_overlay(
    frame_rgb: np.ndarray,
    boxes: list[BBox],
    mask_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Render semi-transparent mask tint + crisp bbox labels for UI & debug inspection."""
    vis = frame_rgb.copy()
    if mask_u8 is not None and np.any(mask_u8 > 127):
        tint = np.zeros_like(vis)
        tint[:, :] = (232, 168, 56)  # Warm amber tint matching Console UI
        m = (mask_u8 > 127)[:, :, None]
        vis = np.where(m, (vis.astype(np.float32) * 0.55 + tint.astype(np.float32) * 0.45).astype(np.uint8), vis)

    for b in boxes:
        cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), (112, 184, 240), 2)
        tag = f"watermark {b.score:.2f}" if b.source != "manual" else "watermark"
        ty = max(16, b.y1 - 6)
        cv2.putText(vis, tag, (b.x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 18, 24), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (b.x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
    return vis


def _export_debug_artifacts(
    debug_dir: Path,
    rep_before: np.ndarray,
    rep_after: np.ndarray,
    boxes: list[BBox],
    raw_mask: np.ndarray,
    dilated_mask: np.ndarray,
) -> dict[str, Path]:
    debug_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    overlay = render_detection_overlay(rep_before, boxes, dilated_mask)
    files["overlay"] = save_image_rgb(overlay, debug_dir / "01_detection_overlay.png")
    files["mask_raw"] = save_image_rgb(np.dstack([raw_mask] * 3), debug_dir / "02_mask_raw.png")
    files["mask_dilated"] = save_image_rgb(np.dstack([dilated_mask] * 3), debug_dir / "03_mask_dilated.png")

    # Side-by-side full frame
    sep = np.full((rep_before.shape[0], 4, 3), 24, dtype=np.uint8)
    full_cmp = np.hstack([rep_before, sep, rep_after])
    files["before_after_full"] = save_image_rgb(full_cmp, debug_dir / "04_before_after_full.png")

    # Zoomed crop around primary detected box (or top-left fallback)
    h, w = rep_before.shape[:2]
    if boxes:
        b = boxes[0].expand(36, 36, w, h)
    else:
        b = BBox(0, 0, min(w, 320), min(h, 160))
    crop_b = rep_before[b.y1 : b.y2, b.x1 : b.x2]
    crop_a = rep_after[b.y1 : b.y2, b.x1 : b.x2]
    # Upscale 2x for crisp visual verification
    crop_b2 = cv2.resize(crop_b, (crop_b.shape[1] * 2, crop_b.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    crop_a2 = cv2.resize(crop_a, (crop_a.shape[1] * 2, crop_a.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    zsep = np.full((crop_b2.shape[0], 6, 3), 24, dtype=np.uint8)
    zoom_cmp = np.hstack([crop_b2, zsep, crop_a2])
    files["before_after_zoom"] = save_image_rgb(zoom_cmp, debug_dir / "05_before_after_zoom.png")

    # Pixel diff heatmap proving exterior is 100% untouched (pure black outside mask!)
    diff = np.abs(rep_before.astype(np.int16) - rep_after.astype(np.int16)).max(axis=2).astype(np.uint8)
    diff_vis = np.clip(diff.astype(np.float32) * 5.0, 0, 255).astype(np.uint8)
    files["pixel_diff"] = save_image_rgb(np.dstack([diff_vis] * 3), debug_dir / "06_pixel_diff.png")

    return files
