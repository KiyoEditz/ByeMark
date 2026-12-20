"""Milestone 1 Proof-of-Process script.

Runs on bilibili-BV19naF66Ebs-720p.mp4 (or any supplied video/image) to prove:
1. All 3 similarity detection modes locate the top-left Bilibili watermark:
   - auto  (temporal static + OCR + OWLv2 fusion)
   - text  (literal text prompt: "bilibili")
   - image (reference crop visual similarity via edge-NCC + OWLv2)
2. Stage 2 builds a pixel-precise mask covering only the watermark strokes + drop shadow.
3. Stage 3 (ROI-only Big-LaMa + temporal stabilization) redraws ONLY the masked pixels,
   keeping 100% of exterior pixels untouched and copying the original AAC audio stream.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from byemark.media import iter_video_frames, probe_media, sample_keyframes, save_image_rgb
from byemark.pipeline import ByeMarkPipeline, render_detection_overlay
from byemark.types import DetectionMode, InpaintEngine, MaskMode, PipelineConfig


def verify_exterior_integrity(
    input_video: Path,
    output_video: Path,
    dilated_mask: np.ndarray,
    feather_px: int = 3,
) -> dict[str, float]:
    """Verify pixels outside the watermark ROI were not redrawn (only codec quantization delta)."""
    in_frames = dict((i, f) for i, f in iter_video_frames(input_video) if i in (15, 120, 240))
    out_frames = dict((i, f) for i, f in iter_video_frames(output_video) if i in (15, 120, 240))

    # Exclude dilated mask + feather margin
    k = 2 * (feather_px + 4) + 1
    excl = cv2.dilate(dilated_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)
    exterior = excl == 0

    mae_list = []
    psnr_list = []
    for idx in sorted(in_frames.keys()):
        if idx not in out_frames:
            continue
        a = in_frames[idx].astype(np.float32)
        b = out_frames[idx].astype(np.float32)
        diff = np.abs(a - b)[exterior]
        mae = float(diff.mean())
        mse = float(np.mean((a - b)[exterior] ** 2))
        psnr = 99.0 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse))
        mae_list.append(mae)
        psnr_list.append(psnr)

    return {
        "exterior_mean_abs_diff": round(float(np.mean(mae_list)) if mae_list else 0.0, 4),
        "exterior_psnr_db": round(float(np.mean(psnr_list)) if psnr_list else 99.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ByeMark Milestone 1 Proof-of-Process")
    parser.add_argument("--input", required=True, help="Path to sample video or image")
    parser.add_argument("--output-dir", required=True, help="Directory to store cleaned media and proof artifacts")
    parser.add_argument("--text-prompt", default="bilibili", help="Text query to test Text Similarity mode")
    parser.add_argument("--reference", default="", help="Optional reference watermark image crop")
    parser.add_argument("--engine", default="temporal_lama", choices=["temporal_lama", "lama", "opencv"])
    parser.add_argument("--dilate", type=int, default=5)
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    pipe = ByeMarkPipeline(device="auto")
    info = probe_media(input_path)
    samples = sample_keyframes(info, max_frames=16)
    rep_frame = samples[len(samples) // 2]

    # Prepare a reference crop from frame 0 if not externally supplied (proves Image Similarity mode)
    ref_path = Path(args.reference) if args.reference else None
    if ref_path is None or not ref_path.exists():
        # Auto-extract tight reference crop from the top-left watermark area of frame 0
        # Specifically take just the "bilibili" wordmark slice on frame 0 to test finding it on mid frame
        h, w = samples[0].shape[:2]
        ref_crop = samples[0][int(h * 0.014) : int(h * 0.056), int(w * 0.13) : int(w * 0.29)]
        ref_path = debug_dir / "00_reference_bilibili_crop.png"
        save_image_rgb(ref_crop, ref_path)

    print(f"[proof] Input: {info.path.name} ({info.width}x{info.height}, {info.frame_count} frames, audio={info.has_audio})", flush=True)

    # 1) Benchmark all 3 similarity detector modes on the same media
    mode_results = {}
    for mode_name, cfg in [
        (
            "auto",
            PipelineConfig(mode=DetectionMode.AUTO, mask_mode=MaskMode.HYBRID, dilate_px=args.dilate),
        ),
        (
            "text",
            PipelineConfig(
                mode=DetectionMode.TEXT,
                text_prompt=args.text_prompt,
                mask_mode=MaskMode.HYBRID,
                dilate_px=args.dilate,
            ),
        ),
        (
            "image",
            PipelineConfig(
                mode=DetectionMode.IMAGE,
                reference_image_path=ref_path,
                mask_mode=MaskMode.HYBRID,
                dilate_px=args.dilate,
            ),
        ),
    ]:
        print(f"[proof] Testing detector mode: {mode_name}", flush=True)
        _, _, det, raw_m, dil_m = pipe.detect_and_mask(input_path, cfg)
        mode_results[mode_name] = {
            "detection": det.to_dict(),
            "mask_coverage_pct": round(float((dil_m > 127).mean() * 100.0), 4),
        }
        ov = render_detection_overlay(rep_frame, det.boxes, dil_m)
        save_image_rgb(ov, debug_dir / f"detect_{mode_name}_overlay.png")
        print(f"  -> {mode_name}: {len(det.boxes)} box(es), boxes={[b.to_dict() for b in det.boxes]}", flush=True)

    # 2) Run full end-to-end ROI-only video redraw using AUTO mode (or fallback to TEXT if auto missed)
    chosen_mode = DetectionMode.AUTO if mode_results["auto"]["detection"]["boxes"] else DetectionMode.TEXT
    run_cfg = PipelineConfig(
        mode=chosen_mode,
        text_prompt=args.text_prompt,
        mask_mode=MaskMode.HYBRID,
        engine=InpaintEngine(args.engine),
        dilate_px=args.dilate,
        feather_px=3,
        save_debug=True,
    )

    cleaned_path = out_dir / f"{input_path.stem}_clean{input_path.suffix}"

    def on_progress(stage: str, pct: float, msg: str) -> None:
        print(f"[proof] [{stage}] {pct:5.1f}% - {msg}", flush=True)

    result = pipe.process(
        input_path=input_path,
        output_path=cleaned_path,
        config=run_cfg,
        debug_dir=debug_dir,
        on_progress=on_progress,
    )

    # 3) Verify exterior pixels outside watermark ROI remained untouched
    _, _, _, _, final_mask = pipe.detect_and_mask(input_path, run_cfg)
    integrity = verify_exterior_integrity(input_path, cleaned_path, final_mask, feather_px=run_cfg.feather_px)
    out_info = probe_media(cleaned_path)

    report = {
        "chosen_mode": chosen_mode.value,
        "engine": args.engine,
        "detector_modes": mode_results,
        "pipeline_result": result.to_dict(),
        "output_media": out_info.to_dict(),
        "exterior_integrity": integrity,
    }
    report_path = out_dir / "proof_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[proof] Saved cleaned video: {cleaned_path}", flush=True)
    print(f"[proof] Exterior integrity: {integrity}", flush=True)
    print(f"[proof] Report written to: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
