"""Stage 3: ROI-only inpainting (Big-LaMa TorchScript + Temporal Stabilization + OpenCV fallback).

Key design guarantee:
Only pixels inside the dilated + feathered watermark mask are redrawn.
100% of pixels outside the watermark ROI remain bit-for-bit identical to the input frame.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from byemark.segmenters.mask_builder import create_feather_alpha
from byemark.types import InpaintEngine

BIG_LAMA_URLS = [
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
    "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.pt",
]


def _default_cache_dir() -> Path:
    d = Path.home() / ".cache" / "byemark"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_big_lama_weights(cache_dir: Path | None = None) -> Path:
    target = (cache_dir or _default_cache_dir()) / "big-lama.pt"
    if target.exists() and target.stat().st_size > 100_000_000:
        return target
    last_err: Exception | None = None
    for url in BIG_LAMA_URLS:
        tmp = target.with_suffix(".pt.part")
        try:
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size > 100_000_000:
                tmp.replace(target)
                return target
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download big-lama.pt weights: {last_err}")


def compute_roi_slices(
    mask: np.ndarray,
    context_scale: float = 2.4,
    min_roi_size: int = 256,
) -> list[tuple[int, int, int, int]]:
    """Split disconnected mask regions into padded ROI boxes (x1, y1, x2, y2)."""
    h, w = mask.shape[:2]
    binary = (mask > 127).astype(np.uint8)
    if not np.any(binary):
        return []

    # Group mask components that sit near each other into shared context ROIs
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (65, 65))
    grouped = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    rois: list[tuple[int, int, int, int]] = []
    for i in range(1, num_l):
        x, y, bw, bh, area = stats[i]
        if area <= 0:
            continue
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        rw = max(min_roi_size, int(round(bw * context_scale)))
        rh = max(min_roi_size, int(round(bh * context_scale)))
        x1 = int(max(0, round(cx - rw / 2.0)))
        y1 = int(max(0, round(cy - rh / 2.0)))
        x2 = int(min(w, x1 + rw))
        y2 = int(min(h, y1 + rh))
        # Re-shift left/up if clamped at right/bottom edge
        x1 = max(0, x2 - rw)
        y1 = max(0, y2 - rh)
        rois.append((x1, y1, x2, y2))
    return rois


class RoiInpainter:
    """Inpainter that crops only watermark ROIs, redraws masked pixels, and preserves the rest."""

    def __init__(
        self,
        engine: InpaintEngine = InpaintEngine.TEMPORAL_LAMA,
        device: str = "auto",
    ) -> None:
        self.engine = engine
        self._device_pref = device
        self._lama_model: Any | None = None
        self._device: str = "cpu"
        self._prev_roi_state: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def reset_temporal_state(self) -> None:
        self._prev_roi_state.clear()

    def _ensure_lama(self) -> tuple[Any, str] | None:
        if self._lama_model is not None:
            return self._lama_model, self._device
        try:
            import torch

            if self._device_pref == "auto":
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._device = self._device_pref

            weights_path = ensure_big_lama_weights()
            model = torch.jit.load(str(weights_path), map_location=self._device)
            model.eval()
            self._lama_model = model
            return self._lama_model, self._device
        except Exception:
            return None

    def inpaint_frame(
        self,
        frame_rgb: np.ndarray,
        mask_u8: np.ndarray,
        feather_px: int = 3,
        context_scale: float = 2.4,
        rois: list[tuple[int, int, int, int]] | None = None,
        feather_alpha: np.ndarray | None = None,
        temporal_blend: float = 0.0,
    ) -> np.ndarray:
        """Redraw ONLY the masked area of frame_rgb, leaving all other pixels untouched."""
        if not np.any(mask_u8 > 127):
            return frame_rgb.copy()

        active_rois = rois if rois is not None else compute_roi_slices(mask_u8, context_scale=context_scale)
        alpha_full = feather_alpha if feather_alpha is not None else create_feather_alpha(mask_u8, feather_px)
        out = frame_rgb.copy()

        use_lama = self.engine in (InpaintEngine.LAMA, InpaintEngine.TEMPORAL_LAMA)
        lama_bundle = self._ensure_lama() if use_lama else None

        for roi_idx, (x1, y1, x2, y2) in enumerate(active_rois):
            roi_img = frame_rgb[y1:y2, x1:x2]
            roi_mask = mask_u8[y1:y2, x1:x2]
            roi_alpha = alpha_full[y1:y2, x1:x2]
            if not np.any(roi_mask > 127):
                continue

            if lama_bundle is not None:
                pred = self._run_lama_roi(roi_img, roi_mask, lama_bundle)
            else:
                pred = _run_opencv_roi(roi_img, roi_mask)

            # Optional temporal stabilization for smooth flicker-free video redraws
            if temporal_blend > 0.0 and self.engine == InpaintEngine.TEMPORAL_LAMA:
                pred = self._apply_temporal_stabilization(
                    roi_idx=roi_idx,
                    roi_img=roi_img,
                    roi_pred=pred,
                    roi_mask=roi_mask,
                    blend=temporal_blend,
                )

            # Composite ONLY where alpha > 0, keeping untouched background exact
            a3 = roi_alpha[:, :, None]
            blended = (pred.astype(np.float32) * a3 + roi_img.astype(np.float32) * (1.0 - a3))
            out[y1:y2, x1:x2] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

        return out

    def _run_lama_roi(
        self,
        roi_rgb: np.ndarray,
        roi_mask: np.ndarray,
        lama_bundle: tuple[Any, str],
    ) -> np.ndarray:
        import torch

        model, device = lama_bundle
        rh, rw = roi_rgb.shape[:2]

        # Pad to multiple of 8 using reflection so borders have natural texture
        pad_h = (8 - rh % 8) % 8
        pad_w = (8 - rw % 8) % 8
        if pad_h or pad_w:
            img_p = cv2.copyMakeBorder(roi_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            mask_p = cv2.copyMakeBorder(roi_mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        else:
            img_p = roi_rgb
            mask_p = roi_mask

        img_t = torch.from_numpy(img_p.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        mask_t = torch.from_numpy((mask_p > 127).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            res = model(img_t, mask_t)[0]

        res_np = res.permute(1, 2, 0).detach().cpu().numpy()
        # Handle both [0, 1] and [0, 255] TorchScript variants safely
        if float(res_np.max()) <= 1.5:
            res_np = res_np * 255.0
        res_u8 = np.clip(np.round(res_np[:rh, :rw]), 0, 255).astype(np.uint8)
        return res_u8

    def _apply_temporal_stabilization(
        self,
        roi_idx: int,
        roi_img: np.ndarray,
        roi_pred: np.ndarray,
        roi_mask: np.ndarray,
        blend: float = 0.45,
    ) -> np.ndarray:
        """Damp frame-to-frame inpainting jitter while following true background motion/lighting."""
        ring = (roi_mask <= 127)
        prev = self._prev_roi_state.get(roi_idx)
        pred_f = roi_pred.astype(np.float32)
        img_f = roi_img.astype(np.float32)

        if prev is None:
            self._prev_roi_state[roi_idx] = (img_f, pred_f)
            return roi_pred

        prev_img_f, prev_pred_f = prev
        # Measure how much the unmasked ring around the watermark changed between frames
        if np.any(ring):
            ring_mad = float(np.mean(np.abs(img_f[ring] - prev_img_f[ring])))
            # Track global luminance/color drift in surrounding pixels
            ring_shift = np.mean(img_f[ring] - prev_img_f[ring], axis=0)
        else:
            ring_mad = 25.0
            ring_shift = np.zeros(3, dtype=np.float32)

        # If scene cut or rapid motion occurred in the ROI, drop temporal weight automatically
        adaptive_w = blend * float(np.exp(-ring_mad / 10.0))
        stabilized = pred_f * (1.0 - adaptive_w) + (prev_pred_f + ring_shift[None, None, :]) * adaptive_w
        stabilized = np.clip(stabilized, 0.0, 255.0)
        self._prev_roi_state[roi_idx] = (img_f, stabilized)
        return np.round(stabilized).astype(np.uint8)


def _run_opencv_roi(roi_rgb: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
    mask_bin = (roi_mask > 127).astype(np.uint8) * 255
    res_bgr = cv2.inpaint(bgr, mask_bin, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
