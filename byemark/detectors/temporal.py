"""Temporal static watermark detection across video / animated frames.

Exploits the fact that a static watermark (even semi-transparent like Bilibili's
top-left uploader + logo overlay) produces persistent high-frequency edges and
positive/negative luminance contrast at the exact same pixel coordinates across
time, whereas moving foreground/background content varies.
"""

from __future__ import annotations

import cv2
import numpy as np

from byemark.types import BBox


def compute_temporal_edge_map(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return (persistent_edge_map, median_highpass_map) in float32 [0, 1]."""
    if not frames:
        raise ValueError("frames must not be empty")

    grads = []
    highpasses = []
    for rgb in frames:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        grads.append(mag)

        blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=7.0)
        hp = np.abs(gray - blur)
        highpasses.append(hp)

    grad_stack = np.stack(grads, axis=0)
    hp_stack = np.stack(highpasses, axis=0)

    # 20th percentile across time suppresses transient moving edges while
    # preserving edges that remain fixed across >=80% of sampled frames.
    p20_grad = np.percentile(grad_stack, 20, axis=0).astype(np.float32)
    std_grad = np.std(grad_stack, axis=0).astype(np.float32)
    # High persistence + low temporal variance = static overlay
    persistence = p20_grad / (1.0 + 1.5 * std_grad)

    p25_hp = np.percentile(hp_stack, 25, axis=0).astype(np.float32)
    return persistence, p25_hp


def detect_temporal_static_candidates(
    frames: list[np.ndarray],
    margin_ratio: float = 0.28,
) -> list[BBox]:
    """Find compact static overlay candidates near frame perimeter / corners."""
    if len(frames) < 2:
        return []

    h, w = frames[0].shape[:2]
    persistence, hp_map = compute_temporal_edge_map(frames)

    # Normalize combined static-detail energy
    score_map = persistence * 0.7 + hp_map * 0.3
    mx = float(np.percentile(score_map, 99.7))
    if mx <= 1e-4:
        return []
    norm = np.clip(score_map / mx, 0.0, 1.0)

    # Perimeter mask (watermarks live in corners/edges unless full-frame tiled)
    perim = np.zeros((h, w), dtype=np.uint8)
    my = max(32, int(h * margin_ratio))
    mx_px = max(32, int(w * margin_ratio))
    perim[:my, :] = 1
    perim[h - my :, :] = 1
    perim[:, :mx_px] = 1
    perim[:, w - mx_px :] = 1

    # Threshold persistent edges inside perimeter
    binary = ((norm >= 0.24) & (perim > 0)).astype(np.uint8) * 255

    # Group horizontally adjacent glyphs/logo strokes (e.g. "婉O呐" + "bilibili")
    close_w = max(15, int(w * 0.032))
    close_h = max(7, int(h * 0.012))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, close_h))
    grouped = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

    # Remove tiny isolated noise specks
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grouped = cv2.morphologyEx(grouped, cv2.MORPH_OPEN, kernel_open)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    candidates: list[BBox] = []

    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        # Reject tiny specks
        if bw < 22 or bh < 10 or area < 180:
            continue
        # Reject full-width / full-height architectural lines (wall baseboards, frames)
        if bw > w * 0.62 or bh > h * 0.38:
            continue
        aspect = bw / max(1, bh)
        if aspect > 14.0 or aspect < 0.25:
            continue

        # Measure edge richness inside candidate (text/logos have dense internal stroke edges)
        roi_edges = (binary[y : y + bh, x : x + bw] > 0).mean()
        if roi_edges < 0.05:
            continue

        mean_energy = float(norm[y : y + bh, x : x + bw].mean())
        # Corner bonus: watermarks sit near top/bottom corners
        in_corner = (
            (x < w * 0.35 or (x + bw) > w * 0.65)
            and (y < h * 0.25 or (y + bh) > h * 0.75)
        )
        conf = min(0.95, 0.35 + mean_energy * 0.9 + (0.15 if in_corner else 0.0))

        box = BBox(
            x1=int(x),
            y1=int(y),
            x2=int(x + bw),
            y2=int(y + bh),
            score=conf,
            label="static_overlay",
            source="temporal_static",
        ).expand(6, 6, w, h)
        candidates.append(box)

    candidates.sort(key=lambda b: b.score, reverse=True)
    return candidates
