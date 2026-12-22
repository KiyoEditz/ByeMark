"""Async job store, chunked upload manager, thumbnail extractor, and backup-sync bridge."""

from __future__ import annotations

import base64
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
from typing import Any, Callable

from PIL import Image

from byemark.media import probe_media, sample_keyframes, save_image_rgb
from byemark.pipeline import ByeMarkPipeline, render_detection_overlay
from byemark.types import (
    BBox,
    DetectionMode,
    InpaintEngine,
    MaskMode,
    MediaInfo,
    MediaKind,
    PipelineConfig,
)
from server.runtime import log_hub, set_active_job_count, touch_activity


def _safe_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "media.bin"


def _make_thumbnail(src_image_path: Path, dst_thumb_path: Path, max_w: int = 180) -> Path:
    with Image.open(src_image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w > max_w:
            nh = max(1, int(round(h * (max_w / w))))
            im = im.resize((max_w, nh), Image.LANCZOS)
        dst_thumb_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst_thumb_path, format="JPEG", quality=76, optimize=True)
    return dst_thumb_path


@dataclass
class JobState:
    job_id: str
    job_dir: Path
    input_path: Path | None = None
    reference_path: Path | None = None
    manual_mask_path: Path | None = None
    output_path: Path | None = None
    preview_path: Path | None = None
    thumb_path: Path | None = None
    overlay_path: Path | None = None
    mask_path: Path | None = None
    info: MediaInfo | None = None
    media_dict_fallback: dict[str, Any] | None = None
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
    cleaned_filename: str = ""
    archived: bool = False  # True when loaded from terminal JSON index before assets are hydrated
    has_backup_original: bool = False
    has_backup_cleaned: bool = False
    listeners: list[queue.Queue] = field(default_factory=list)

    @property
    def is_hydrated(self) -> bool:
        has_in = self.input_path is not None and self.input_path.exists()
        has_out = self.output_path is not None and self.output_path.exists()
        if self.status == "done":
            return has_out and (has_in or not self.has_backup_original)
        return has_in

    def media_summary(self) -> dict[str, Any] | None:
        if self.info is not None:
            return self.info.to_dict()
        return self.media_dict_fallback

    def to_public_dict(self) -> dict[str, Any]:
        has_in = self.input_path is not None and self.input_path.exists()
        has_out = self.output_path is not None and self.output_path.exists()
        has_prev = self.preview_path is not None and self.preview_path.exists()
        has_thumb = self.thumb_path is not None and self.thumb_path.exists()
        return {
            "job_id": self.job_id,
            "job_url": f"/job/{self.job_id}",
            "filename": self.original_filename or (self.info.path.name if self.info else ""),
            "cleaned_filename": self.cleaned_filename or (self.output_path.name if self.output_path else ""),
            "created_at": round(self.created_at, 2),
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 1),
            "message": self.message,
            "error": self.error,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "media": self.media_summary(),
            "detection": self.detection,
            "mask_coverage_pct": round(self.mask_coverage_pct, 3),
            "has_reference": self.reference_path is not None and self.reference_path.exists(),
            "archived": self.archived,
            "hydrated": self.is_hydrated,
            "has_local_original": has_in,
            "has_local_cleaned": has_out,
            "thumb_url": f"/api/jobs/{self.job_id}/file/thumb" if has_thumb else None,
            "preview_url": f"/api/jobs/{self.job_id}/file/preview" if has_prev else (f"/api/jobs/{self.job_id}/file/thumb" if has_thumb else None),
            "overlay_url": f"/api/jobs/{self.job_id}/file/overlay" if self.overlay_path and self.overlay_path.exists() else None,
            "mask_url": f"/api/jobs/{self.job_id}/file/mask" if self.mask_path and self.mask_path.exists() else None,
            "input_url": f"/api/jobs/{self.job_id}/file/input" if has_in else None,
            "output_url": f"/api/jobs/{self.job_id}/file/output" if has_out else None,
            "download_url": f"/api/jobs/{self.job_id}/download" if has_out else None,
        }

    def to_history_record(self) -> dict[str, Any]:
        """Minimal metadata record synced to terminal jobs_index.json (no frames/masks)."""
        thumb_b64 = ""
        if self.thumb_path and self.thumb_path.exists():
            try:
                thumb_b64 = base64.b64encode(self.thumb_path.read_bytes()).decode("ascii")
            except Exception:
                thumb_b64 = ""
        return {
            "job_id": self.job_id,
            "filename": self.original_filename,
            "cleaned_filename": self.cleaned_filename or (self.output_path.name if self.output_path else ""),
            "created_at": round(self.created_at, 2),
            "status": self.status,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "mask_coverage_pct": round(self.mask_coverage_pct, 3),
            "media": self.media_summary(),
            "has_original": bool(self.input_path and self.input_path.exists()) or self.has_backup_original,
            "has_cleaned": bool(self.output_path and self.output_path.exists()) or self.has_backup_cleaned,
            "thumb_b64": thumb_b64,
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
    """Thread-safe manager for uploads, detection, inpainting, history sync, and hydration."""

    def __init__(self, root_dir: Path | None = None, device: str = "auto") -> None:
        default_root = Path(
            os.environ.get("BYEMARK_DATA_DIR", "/tmp/byemark_jobs" if os.name != "nt" else ".byemark_jobs")
        )
        self.root_dir = (root_dir or default_root).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = ByeMarkPipeline(device=device)
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._active_count = 0
        self._on_job_completed: Callable[[dict[str, Any]], None] | None = None

    def set_job_completed_callback(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._on_job_completed = cb

    def _bump_active(self, delta: int) -> None:
        with self._lock:
            self._active_count = max(0, self._active_count + delta)
            cnt = self._active_count
        set_active_job_count(cnt)

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_public_dict() for j in ordered[:limit]]

    def import_history_index(self, entries: list[dict[str, Any]]) -> int:
        """Import lightweight job history metadata + thumbnails synced from local terminal."""
        imported = 0
        for item in entries:
            jid = str(item.get("job_id", "")).strip()
            if not jid or not re.match(r"^[A-Za-z0-9_-]{4,32}$", jid):
                continue
            with self._lock:
                existing = self._jobs.get(jid)
            if existing is not None:
                continue

            job_dir = self.root_dir / jid
            job_dir.mkdir(parents=True, exist_ok=True)

            thumb_path: Path | None = None
            thumb_b64 = str(item.get("thumb_b64", "") or "")
            if thumb_b64:
                try:
                    tpath = job_dir / "thumb.jpg"
                    tpath.write_bytes(base64.b64decode(thumb_b64))
                    thumb_path = tpath
                except Exception:
                    thumb_path = None

            job = JobState(
                job_id=jid,
                job_dir=job_dir,
                thumb_path=thumb_path,
                media_dict_fallback=item.get("media"),
                mask_coverage_pct=float(item.get("mask_coverage_pct", 0.0) or 0.0),
                status=str(item.get("status", "done")),
                stage="done" if item.get("status", "done") == "done" else "ready",
                progress=100.0 if item.get("status", "done") == "done" else 0.0,
                message="Backed up on local terminal",
                elapsed_sec=float(item.get("elapsed_sec", 0.0) or 0.0),
                created_at=float(item.get("created_at", time.time()) or time.time()),
                original_filename=str(item.get("filename", f"{jid}.mp4")),
                cleaned_filename=str(item.get("cleaned_filename", "")),
                archived=True,
                has_backup_original=bool(item.get("has_original", True)),
                has_backup_cleaned=bool(item.get("has_cleaned", True)),
            )
            with self._lock:
                self._jobs[jid] = job
            imported += 1

        if imported:
            log_hub.emit(f"[sync] Imported {imported} archived job(s) from terminal index")
        return imported

    # --- Chunked upload (user browser -> Kaggle) ---

    def init_chunked_upload(self, filename: str, total_chunks: int) -> JobState:
        touch_activity("upload_init")
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.root_dir / job_id
        (job_dir / "chunks").mkdir(parents=True, exist_ok=True)
        safe = _safe_filename(filename)
        job = JobState(
            job_id=job_id,
            job_dir=job_dir,
            status="uploading",
            stage="upload",
            message="Waiting for chunks",
            expected_chunks=max(1, int(total_chunks)),
            original_filename=safe,
        )
        with self._lock:
            self._jobs[job_id] = job
        log_hub.emit(f"[upload] Job {job_id} initialized ({safe}, {job.expected_chunks} chunk(s))")
        return job

    def save_chunk(self, job_id: str, chunk_index: int, data: bytes) -> JobState:
        touch_activity("upload_chunk")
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
        touch_activity("upload_complete")
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        chunks_dir = job.job_dir / "chunks"
        out_input = job.job_dir / f"original_{job.original_filename}"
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
        out_input = job.job_dir / f"original_{job.original_filename}"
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
        job.thumb_path = _make_thumbnail(preview_path, job.job_dir / "thumb.jpg")
        job.status = "ready"
        job.stage = "ready"
        job.progress = 0.0
        job.message = f"Ready ({info.width}x{info.height})"
        job.emit()
        log_hub.emit(f"[media] Job {job.job_id} ready: {info.kind.value} {info.width}x{info.height} ({info.frame_count}f)")
        return job

    # --- On-demand hydration (local terminal -> Kaggle for archived jobs) ---

    def init_hydrate_upload(self, job_id: str, kind: str, filename: str, total_chunks: int) -> None:
        touch_activity("hydrate_init")
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        hdir = job.job_dir / f"hydrate_{kind}"
        shutil.rmtree(hdir, ignore_errors=True)
        hdir.mkdir(parents=True, exist_ok=True)
        meta = {"filename": _safe_filename(filename), "total_chunks": max(1, int(total_chunks))}
        (hdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def save_hydrate_chunk(self, job_id: str, kind: str, chunk_index: int, data: bytes) -> None:
        touch_activity("hydrate_chunk")
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        hdir = job.job_dir / f"hydrate_{kind}"
        hdir.mkdir(parents=True, exist_ok=True)
        (hdir / f"{chunk_index:06d}.part").write_bytes(data)

    def complete_hydrate_upload(self, job_id: str, kind: str) -> JobState:
        touch_activity("hydrate_complete")
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        hdir = job.job_dir / f"hydrate_{kind}"
        meta = json.loads((hdir / "meta.json").read_text(encoding="utf-8"))
        fname = meta["filename"]
        total_chunks = int(meta["total_chunks"])

        if kind == "original":
            target = job.job_dir / f"original_{fname}"
        elif kind == "cleaned":
            target = job.job_dir / fname
        else:
            raise ValueError(f"Unsupported hydrate kind: {kind}")

        with target.open("wb") as fout:
            for idx in range(total_chunks):
                part = hdir / f"{idx:06d}.part"
                if not part.exists():
                    raise ValueError(f"Missing hydrate chunk {idx}")
                with part.open("rb") as fin:
                    shutil.copyfileobj(fin, fout, length=1024 * 1024)
        shutil.rmtree(hdir, ignore_errors=True)

        if kind == "original":
            job.input_path = target
            try:
                job.info = probe_media(target)
                if job.preview_path is None or not job.preview_path.exists():
                    samples = sample_keyframes(job.info, max_frames=1)
                    if samples:
                        job.preview_path = save_image_rgb(samples[0], job.job_dir / "preview.png")
            except Exception:
                pass
        elif kind == "cleaned":
            job.output_path = target
            job.cleaned_filename = target.name

        if job.is_hydrated:
            job.message = "Loaded from terminal backup"
        log_hub.emit(f"[sync] Hydrated {kind} asset for job {job_id} ({target.stat().st_size // 1024} KB)")
        job.emit()
        return job

    def save_reference_image(self, job_id: str, filename: str, data: bytes) -> JobState:
        touch_activity("reference")
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        ref_path = job.job_dir / f"ref_{_safe_filename(filename)}"
        ref_path.write_bytes(data)
        job.reference_path = ref_path
        job.emit()
        return job

    def save_manual_mask(self, job_id: str, data: bytes) -> JobState:
        touch_activity("manual_mask")
        job = self.get(job_id)
        if job is None:
            raise KeyError("Job not found")
        mask_path = job.job_dir / "manual_mask.png"
        mask_path.write_bytes(data)
        job.manual_mask_path = mask_path
        job.emit()
        return job

    def run_detect_preview(self, job_id: str, payload: dict[str, Any]) -> JobState:
        touch_activity("detect_start")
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
        log_hub.emit(f"[detect] Job {job_id}: running {cfg.mode.value} similarity detection")

        self._bump_active(1)
        try:
            with self._gpu_lock:
                _, samples, detection, _, dilated_mask = self.pipeline.detect_and_mask(job.input_path, cfg)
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
            log_hub.emit(f"[detect] Job {job_id}: {len(detection.boxes)} region(s), mask {job.mask_coverage_pct:.2f}%")
            return job
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.message = f"Detection failed: {exc}"
            job.emit()
            log_hub.emit(f"[detect] Job {job_id} error: {exc}", level="ERROR")
            raise
        finally:
            self._bump_active(-1)
            touch_activity("detect_end")

    def start_processing(self, job_id: str, payload: dict[str, Any]) -> JobState:
        touch_activity("process_start")
        job = self.get(job_id)
        if job is None or job.input_path is None:
            raise KeyError("Job or input media not found")

        cfg = self._build_config(job, payload)
        stem = Path(job.original_filename).stem
        ext = Path(job.original_filename).suffix.lower() or ".png"
        if job.info and job.info.kind == MediaKind.VIDEO and ext not in (".mp4", ".webm", ".mkv", ".mov"):
            ext = ".mp4"
        out_path = job.job_dir / f"{stem}_clean{ext}"

        job.status = "processing"
        job.stage = "queued"
        job.progress = 2.0
        job.message = "Queued for GPU processing"
        job.error = None
        job.cleaned_filename = out_path.name
        job.emit()
        log_hub.emit(f"[job] Job {job_id} queued ({cfg.mode.value} / {cfg.engine.value})")

        thread = threading.Thread(
            target=self._process_worker,
            args=(job, out_path, cfg),
            daemon=True,
        )
        thread.start()
        return job

    def _process_worker(self, job: JobState, out_path: Path, cfg: PipelineConfig) -> None:
        self._bump_active(1)
        last_log_pct = -10.0

        def on_progress(stage: str, pct: float, msg: str) -> None:
            nonlocal last_log_pct
            touch_activity("process_tick")
            job.stage = stage
            job.progress = pct
            job.message = msg
            job.emit()
            if pct - last_log_pct >= 12.0 or stage in ("probe", "detect", "mask", "done"):
                last_log_pct = pct
                log_hub.emit(f"[job:{job.job_id}] [{stage}] {pct:5.1f}% - {msg}")

        try:
            with self._gpu_lock:
                res = self.pipeline.process(
                    input_path=job.input_path,
                    output_path=out_path,
                    config=cfg,
                    debug_dir=None,  # Never store intermediate frame dumps on disk
                    on_progress=on_progress,
                )
            job.output_path = res.output_path
            job.cleaned_filename = res.output_path.name
            job.detection = res.detection.to_dict()
            job.mask_coverage_pct = res.mask_coverage_pct
            job.elapsed_sec = res.elapsed_sec
            job.archived = False
            job.has_backup_original = True
            job.has_backup_cleaned = True
            job.status = "done"
            job.stage = "done"
            job.progress = 100.0
            job.message = f"Cleaned in {res.elapsed_sec:.1f}s"
            job.emit()
            log_hub.emit(f"[job:{job.job_id}] Completed in {res.elapsed_sec:.1f}s -> {out_path.name}")

            if self._on_job_completed is not None:
                try:
                    self._on_job_completed(job.to_history_record())
                except Exception:
                    pass
        except Exception as exc:
            job.status = "error"
            job.stage = "error"
            job.error = str(exc)
            job.message = str(exc)
            job.emit()
            log_hub.emit(f"[job:{job.job_id}] Failed: {exc}", level="ERROR")
        finally:
            self._bump_active(-1)
            touch_activity("process_end")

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
            save_debug=False,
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
