"""Full visual media I/O for ByeMark: static images, animated GIF/WebP/APNG, and video."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageSequence

from byemark.types import MediaInfo, MediaKind

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".avif"}
ANIMATED_CANDIDATE_EXTS = {".gif", ".webp", ".apng"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".flv", ".m4v", ".ts", ".wmv"}


def detect_media_kind(path: Path) -> MediaKind:
    ext = path.suffix.lower()
    if ext in VIDEO_EXTS:
        return MediaKind.VIDEO
    if ext in ANIMATED_CANDIDATE_EXTS:
        try:
            with Image.open(path) as img:
                n_frames = getattr(img, "n_frames", 1)
                if n_frames > 1:
                    return MediaKind.ANIMATED
        except Exception:
            pass
        return MediaKind.IMAGE
    if ext in IMAGE_EXTS:
        return MediaKind.IMAGE
    # Fallback: try Pillow first, then OpenCV
    try:
        with Image.open(path) as img:
            if getattr(img, "n_frames", 1) > 1:
                return MediaKind.ANIMATED
            return MediaKind.IMAGE
    except Exception:
        return MediaKind.VIDEO


def probe_media(path: str | Path) -> MediaInfo:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    kind = detect_media_kind(path)
    file_size = path.stat().st_size

    if kind == MediaKind.IMAGE:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            fmt = (img.format or path.suffix.lstrip(".")).lower()
        return MediaInfo(
            path=path,
            kind=MediaKind.IMAGE,
            width=w,
            height=h,
            fps=0.0,
            frame_count=1,
            duration_sec=0.0,
            has_audio=False,
            codec=fmt,
            file_size=file_size,
        )

    if kind == MediaKind.ANIMATED:
        with Image.open(path) as img:
            w, h = img.size
            durations = []
            for frame in ImageSequence.Iterator(img):
                durations.append(float(frame.info.get("duration", 100)) / 1000.0)
            n_frames = max(1, len(durations))
            total_dur = max(0.01, sum(durations))
            fps = n_frames / total_dur
            fmt = (img.format or path.suffix.lstrip(".")).lower()
        return MediaInfo(
            path=path,
            kind=MediaKind.ANIMATED,
            width=w,
            height=h,
            fps=fps,
            frame_count=n_frames,
            duration_sec=total_dur,
            has_audio=False,
            codec=fmt,
            file_size=file_size,
        )

    # Video probing via ffprobe (preferred) with OpenCV fallback
    if shutil.which("ffprobe"):
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            data = json.loads(res.stdout)
            v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
            has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
            if v_stream:
                w = int(v_stream["width"])
                h = int(v_stream["height"])
                fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1")
                duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
                nb_raw = v_stream.get("nb_frames")
                if nb_raw and str(nb_raw).isdigit():
                    frame_count = int(nb_raw)
                elif duration > 0 and fps > 0:
                    frame_count = max(1, int(round(duration * fps)))
                else:
                    frame_count = _count_frames_cv2(path)
                return MediaInfo(
                    path=path,
                    kind=MediaKind.VIDEO,
                    width=w,
                    height=h,
                    fps=fps,
                    frame_count=frame_count,
                    duration_sec=duration if duration > 0 else frame_count / max(1e-3, fps),
                    has_audio=has_audio,
                    codec=str(v_stream.get("codec_name", "")),
                    file_size=file_size,
                )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {path}")
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    finally:
        cap.release()
    return MediaInfo(
        path=path,
        kind=MediaKind.VIDEO,
        width=w,
        height=h,
        fps=fps,
        frame_count=frame_count,
        duration_sec=frame_count / max(1e-3, fps),
        has_audio=False,
        codec="unknown",
        file_size=file_size,
    )


def _parse_fps(rate: str) -> float:
    if "/" in rate:
        num, den = rate.split("/", 1)
        d = float(den)
        return float(num) / d if d > 0 else 30.0
    return float(rate) if rate else 30.0


def _count_frames_cv2(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.isOpened():
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return max(1, n)


def load_image_rgb(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load an image as RGB uint8 numpy array plus optional alpha channel."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            arr = np.array(rgba, dtype=np.uint8)
            return arr[:, :, :3], arr[:, :, 3]
        return np.array(img.convert("RGB"), dtype=np.uint8), None


def save_image_rgb(rgb: np.ndarray, output_path: str | Path, alpha: np.ndarray | None = None) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower()

    if alpha is not None and ext in (".png", ".webp", ".tiff", ".tif"):
        rgba = np.dstack([rgb, alpha])
        img = Image.fromarray(rgba, mode="RGBA")
    else:
        img = Image.fromarray(rgb, mode="RGB")

    save_kwargs = {}
    if ext in (".jpg", ".jpeg"):
        save_kwargs = {"quality": 96, "subsampling": 0}
    elif ext == ".webp":
        save_kwargs = {"quality": 95, "method": 4}
    img.save(output_path, **save_kwargs)
    return output_path


def load_animated_frames(path: str | Path) -> tuple[list[np.ndarray], list[int], int]:
    """Load all RGB frames, per-frame duration in ms, and loop count."""
    frames: list[np.ndarray] = []
    durations: list[int] = []
    with Image.open(path) as img:
        loop = int(img.info.get("loop", 0))
        for frame in ImageSequence.Iterator(img):
            durations.append(int(frame.info.get("duration", 100)))
            frames.append(np.array(frame.convert("RGB"), dtype=np.uint8))
    return frames, durations, loop


def save_animated_frames(
    frames: list[np.ndarray],
    durations: list[int],
    loop: int,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(f, mode="RGB") for f in frames]
    if not pil_frames:
        raise ValueError("No frames to save")
    ext = output_path.suffix.lower()
    if ext == ".gif":
        pil_frames[0].save(
            output_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=loop,
            optimize=True,
        )
    else:
        pil_frames[0].save(
            output_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=loop,
            quality=92,
        )
    return output_path


def sample_keyframes(info: MediaInfo, max_frames: int = 16) -> list[np.ndarray]:
    """Sample evenly spaced RGB frames from any visual media."""
    if info.kind == MediaKind.IMAGE:
        rgb, _ = load_image_rgb(info.path)
        return [rgb]

    if info.kind == MediaKind.ANIMATED:
        frames, _, _ = load_animated_frames(info.path)
        if len(frames) <= max_frames:
            return frames
        idxs = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        return [frames[i] for i in idxs]

    # Video
    cap = cv2.VideoCapture(str(info.path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {info.path}")
    samples: list[np.ndarray] = []
    try:
        total = max(1, info.frame_count)
        n = min(max_frames, total)
        # Skip extreme start/end fade frames slightly when possible
        start = min(2, total - 1)
        end = max(start, total - 3)
        indices = sorted(set(np.linspace(start, end, n, dtype=int).tolist()))
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                samples.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                samples.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return samples


def iter_video_frames(path: str | Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, rgb_uint8) sequentially from a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            yield idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()


class VideoWriterFFmpeg:
    """Streams RGB24 frames into FFmpeg and remuxes original audio losslessly."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float,
        source_video: str | Path | None = None,
        has_audio: bool = False,
        crf: int = 17,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps if fps > 0 else 30.0
        self.source_video = Path(source_video) if source_video else None
        self.has_audio = has_audio
        self.crf = crf
        self._proc: subprocess.Popen | None = None
        self._cv_writer: cv2.VideoWriter | None = None

    def __enter__(self) -> "VideoWriterFFmpeg":
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.6f}",
                "-i",
                "pipe:0",
            ]
            if self.has_audio and self.source_video is not None:
                cmd += [
                    "-i",
                    str(self.source_video),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:a",
                    "copy",
                    "-shortest",
                ]
            else:
                cmd += ["-map", "0:v:0"]

            ext = self.output_path.suffix.lower()
            if ext == ".webm":
                cmd += ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0"]
            else:
                # Ensure even dimensions for yuv420p if source had odd dimensions
                vf = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
                cmd += [
                    "-vf",
                    vf,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    str(self.crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ]
            cmd.append(str(self.output_path))
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height))
        return self

    def write(self, rgb: np.ndarray) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            stderr = self._proc.stderr.read().decode("utf-8", errors="ignore") if self._proc.stderr else ""
            ret = self._proc.wait()
            if ret != 0 and exc_type is None:
                raise RuntimeError(f"FFmpeg encoding failed (exit {ret}): {stderr}")
        if self._cv_writer is not None:
            self._cv_writer.release()
