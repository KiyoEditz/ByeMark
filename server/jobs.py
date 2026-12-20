"""Async job store and chunked upload manager for ByeMark web converter."""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from byemark.media import probe_media, sample_keyframes, save_image_rgb
from byemark.pipeline import ByeMarkPipeline, render_detection_overlay
from byemark.types import (
    BBox,
    DetectionMode,
    InpaintEngine,
    MaskMode,
    MediaInfo,
    PipelineConfig,
)


def _safe_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "media.bin"


@dataclass
class JobState:
    job_id: str
    job_dir: Path
    input_path: Path | None = None
    reference_path: Path | None = None
    manual_mask_path: Path | None = None
    output_path: Path | None = None
    preview_path: Path | None = None
    overlay_path: Path | None = None
    mask_path: Path | None = None
    info: MediaInfo | None = None
    detection: dict[str, Any] | None = None
    mask_coverage_pct: float = 0.0
    status: str = "uploading"  # uploading | ready | detecting | processing | done | error
    stage: str = "idle"
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    elapsed_sec: float = 0.0
    created_at: float = field(default_factory=time.time)
    expected_chunks: int = 0
    received_chunks: set[int] = field(default_factory=set)
    original_filename: str = ""
    listeners: list[queue.Queue] = field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 1),
            "message": self.message,
            "error": self.error,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "media": self.info.to_dict() if self.info else None,
            "detection": self.detection,
            "mask_coverage_pct": round(self.mask_coverage_pct, 3),
            "has_reference": self.reference_path is not None and self.reference_path.exists(),
            "preview_url": f"/api/jobs/{self.job_id}/file/preview" if self.preview_path and self.preview_path.exists() else None,
            "overlay_url": f"/api/jobs/{self.job_id}/file/overlay" if self.overlay_path and self.overlay_path.exists() else None,
            "mask_url": f"/api/jobs/{self.job_id}/file/mask" if self.mask_path and self.mask_path.exists() else None,
            "input_url": f"/api/jobs/{self.job_id}/file/input" if self.input_path and self.input_path.exists() else None,
            "output_url": f"/api/jobs/{self.job_id}/file/output" if self.output_path and self.output_path.exists() else None,
            "download_url": f"/api/jobs/{self.job_id}/download" if self.output_path and self.output_path.exists() else None,
        }

    def emit(self) -> None:
        payload = self.to_public_dict()
        dead: list[queue.Queue] = []
        for q in list(self.listeners):
            try:
                q.put_nowait(payload)
            except Exception:
                dead.append(q)
        for q in dead:
            if q in self.listeners:
                self.listeners.remove(q)


class JobManager:
    """Thread-safe manager for chunked uploads, detection previews, and background inpainting."""

    def __init__(self, root_dir: Path | None = None, device: str = "auto") -> None:
        default_root = Path(os.environ.get("BYEMARK_DATA_DIR", "/tmp/byemark_jobs" if os.name != "nt" else ".byemark_jobs"))
        self.root_dir = (root_dir or default_root).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = ByeMarkPipeline(device=device)
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_public_dict() for j in ordered[:limit]]

    def init_chunked_upload(self, filename: str, total_chunks: int) -> JobState:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.root_dir / job_id
        (job_dir / "chunks").mkdir(parents=True, exist_ok=True)
        job = JobState(
            job_id=job_id,
            job_dir=job_dir,
            status="uploading",
            stage="upload",
            message="Waiting for chunks",
            expected_chunks=max(1, int(total_chunks)),
            original_filename=_safe_filename(filename),
        )
        with self._lock:
            self._jobs[job_id] = job
        return job

    def save_chunk(self, job_id: str, chunk_index: int, data: bytes) -> JobState:
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        chunk_file = job.job_dir / "chunks" / f"{chunk_index:06d}.part"
        chunk_file.write_bytes(data)
        job.received_chunks.add(chunk_index)
        job.progress = min(99.0, (len(job.received_chunks) / max(1, job.expected_chunks)) * 100.0)
        job.message = f"Uploaded chunk {len(job.received_chunks)}/{job.expected_chunks}"
        return job

    def complete_chunked_upload(self, job_id: str) -> JobState:
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        chunks_dir = job.job_dir / "chunks"
        out_input = job.job_dir / f"input_{job.original_filename}"
        with out_input.open("wb") as fout:
            for idx in range(job.expected_chunks):
                part = chunks_dir / f"{idx:06d}.part"
                if not part.exists():
                    raise ValueError(f"Missing chunk {idx}")
                with part.open("rb") as fin:
                    shutil.copyfileobj(fin, fout, length=1024 * 1024)
        shutil.rmtree(chunks_dir, ignore_errors=True)
        return self._finalize_input(job, out_input)

    def create_from_bytes(self, filename: str, data: bytes) -> JobState:
        job = self.init_chunked_upload(filename, total_chunks=1)
        out_input = job.job_dir / f"input_{job.original_filename}"
        out_input.write_bytes(data)
        shutil.rmtree(job.job_dir / "chunks", ignore_errors=True)
        return self._finalize_input(job, out_input)

    def _finalize_input(self, job: JobState, input_path: Path) -> JobState:
        job.input_path = input_path
        info = probe_media(input_path)
        job.info = info
        samples = sample_keyframes(info, max_frames=3)
        rep = samples[len(samples) // 2]
        preview_path = job.job_dir / "preview.png"
        save_image_rgb(rep, preview_path)
        job.preview_path = preview_path
        job.status = "ready"
        job.stage = "ready"
        job.progress = 0.0
        job.message = f"Ready ({info.width}x{info.height})"
        job.emit()
        return job

    def save_reference_image(self, job_id: str, filename: str, data: bytes) -> JobState:
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        ref_path = job.job_dir / f"ref_{_safe_filename(filename)}"
        ref_path.write_bytes(data)
        job.reference_path = ref_path
        job.emit()
        return job

    def save_manual_mask(self, job_id: str, data: bytes) -> JobState:
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        mask_path = job.job_dir / "manual_mask.png"
        mask_path.write_bytes(data)
        job.manual_mask_path = mask_path
        job.emit()
        return job

    def run_detect_preview(self, job_id: str, payload: dict[str, Any]) -> JobState:
        job = self.get(job_id)
        if job is None or job.input_path is None:
            raise KeyError("Job or input media not found")

        cfg = self._build_config(job, payload)
        job.status = "detecting"
        job.stage = "detect"
        job.progress = 15.0
        job.message = f"Detecting watermark ({cfg.mode.value})"
        job.error = None
        job.emit()

        try:
            with self._gpu_lock:
                _, samples, detection, _, dilated_mask = self.pipeline.detect_and_mask(
                    job.input_path, cfg
                )
            rep = samples[len(samples) // 2]
            overlay = render_detection_overlay(rep, detection.boxes, dilated_mask)
            job.overlay_path = save_image_rgb(overlay, job.job_dir / "overlay.png")
            import numpy as np

            job.mask_path = save_image_rgb(np.dstack([dilated_mask] * 3), job.job_dir / "mask.png")
            job.detection = detection.to_dict()
            job.mask_coverage_pct = float((dilated_mask > 127).mean() * 100.0)
            job.status = "ready"
            job.stage = "detected"
            job.progress = 0.0
            job.message = f"Found {len(detection.boxes)} region(s)" if detection.boxes else "No watermark matched"
            job.emit()
            return job
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.message = f"Detection failed: {exc}"
            job.emit()
            raise

    def start_processing(self, job_id: str, payload: dict[str, Any]) -> JobState:
        job = self.get(job_id)
        if job is None or job.input_path is None:
            raise KeyError("Job or input media not found")

        cfg = self._build_config(job, payload)
        stem = Path(job.original_filename).stem
        ext = Path(job.original_filename).suffix.lower() or ".png"
        if job.info and job.info.kind.value == "video" and ext not in (".mp4", ".webm", ".mkv", ".mov"):
            ext = ".mp4"
        out_path = job.job_dir / f"{stem}_clean{ext}"

        job.status = "processing"
        job.stage = "queued"
        job.progress = 2.0
        job.message = "Queued for GPU processing"
        job.error = None
        job.emit()

        thread = threading.Thread(
            target=self._process_worker,
            args=(job, out_path, cfg),
            daemon=True,
        )
        thread.start()
        return job

    def _process_worker(self, job: JobState, out_path: Path, cfg: PipelineConfig) -> None:
        def on_progress(stage: str, pct: float, msg: str) -> None:
            job.stage = stage
            job.progress = pct
            job.message = msg
            job.emit()

        try:
            debug_dir = job.job_dir / "debug"
            with self._gpu_lock:
                res = self.pipeline.process(
                    input_path=job.input_path,
                    output_path=out_path,
                    config=cfg,
                    debug_dir=debug_dir,
                    on_progress=on_progress,
                )
            job.output_path = res.output_path
            job.detection = res.detection.to_dict()
            job.mask_coverage_pct = res.mask_coverage_pct
            job.elapsed_sec = res.elapsed_sec
            if "overlay" in res.debug_files:
                job.overlay_path = res.debug_files["overlay"]
            if "mask_dilated" in res.debug_files:
                job.mask_path = res.debug_files["mask_dilated"]
            job.status = "done"
            job.stage = "done"
            job.progress = 100.0
            job.message = f"Cleaned in {res.elapsed_sec:.1f}s"
            job.emit()
        except Exception as exc:
            job.status = "error"
            job.stage = "error"
            job.error = str(exc)
            job.message = str(exc)
            job.emit()

    def _build_config(self, job: JobState, payload: dict[str, Any]) -> PipelineConfig:
        mode = DetectionMode(payload.get("mode", "auto"))
        mask_mode = MaskMode(payload.get("mask_mode", "hybrid"))
        engine = InpaintEngine(payload.get("engine", "temporal_lama"))
        manual_boxes = [BBox.from_dict(b) for b in payload.get("manual_boxes", [])]
        return PipelineConfig(
            mode=mode,
            text_prompt=str(payload.get("text_prompt", "") or ""),
            reference_image_path=job.reference_path,
            manual_boxes=manual_boxes,
            manual_mask_path=job.manual_mask_path if payload.get("use_manual_mask") else None,
            mask_mode=mask_mode,
            engine=engine,
            dilate_px=max(0, min(24, int(payload.get("dilate_px", 5)))),
            feather_px=max(0, min(12, int(payload.get("feather_px", 3)))),
            similarity_threshold=float(payload.get("similarity_threshold", 0.25)),
            save_debug=True,
        )

    def subscribe(self, job_id: str) -> queue.Queue:
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        q: queue.Queue = queue.Queue(maxsize=64)
        job.listeners.append(q)
        return q

    def unsubscribe(self, job_id: str, q: queue.Queue) -> None:
        job = self.get(job_id)
        if job and q in job.listeners:
            job.listeners.remove(q)


def sse_format(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"
