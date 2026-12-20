"""FastAPI web server for ByeMark online converter (serves API + responsive Web UI on one port)."""

from __future__ import annotations

import asyncio
import hmac
import mimetypes
import os
import queue
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from server.jobs import JobManager, sse_format

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"

app = FastAPI(title="ByeMark Watermark Remover", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = JobManager()


def _runtime_summary() -> dict[str, Any]:
    gpu_name = "CPU"
    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "status": "ok",
        "cuda": cuda_ok,
        "device": gpu_name,
        "max_chunk_bytes": 8 * 1024 * 1024,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return _runtime_summary()


def _verify_admin_token(x_shutdown_token: str | None) -> Path:
    expected = os.environ.get("BYEMARK_SHUTDOWN_TOKEN", "").strip()
    ctrl_dir = Path(os.environ.get("BYEMARK_CONTROL_DIR", "/tmp/byemark_ctrl"))
    if not expected or not x_shutdown_token or not hmac.compare_digest(x_shutdown_token.strip(), expected):
        raise HTTPException(status_code=403, detail="Forbidden")
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    return ctrl_dir


@app.post("/api/admin/heartbeat")
def admin_heartbeat(x_shutdown_token: str | None = Header(default=None)) -> dict[str, Any]:
    ctrl_dir = _verify_admin_token(x_shutdown_token)
    (ctrl_dir / "heartbeat.ts").write_text(f"{time.time():.3f}", encoding="utf-8")
    return {"ok": True}


@app.post("/api/admin/shutdown")
def admin_shutdown(x_shutdown_token: str | None = Header(default=None)) -> dict[str, Any]:
    ctrl_dir = _verify_admin_token(x_shutdown_token)
    (ctrl_dir / "shutdown.flag").write_text(f"{time.time():.3f}", encoding="utf-8")
    return {"ok": True, "message": "Shutdown signal accepted"}


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    return {"jobs": manager.list_recent(limit=12)}


@app.post("/api/upload/init")
def upload_init(payload: dict[str, Any]) -> dict[str, Any]:
    filename = str(payload.get("filename", "media.bin"))
    total_chunks = int(payload.get("total_chunks", 1))
    job = manager.init_chunked_upload(filename=filename, total_chunks=total_chunks)
    return job.to_public_dict()


@app.put("/api/upload/{job_id}/chunk/{chunk_index}")
async def upload_chunk(job_id: str, chunk_index: int, request: Request) -> dict[str, Any]:
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Empty chunk")
    try:
        job = manager.save_chunk(job_id, chunk_index, data)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"job_id": job.job_id, "received": len(job.received_chunks), "expected": job.expected_chunks}


@app.post("/api/upload/{job_id}/complete")
def upload_complete(job_id: str) -> dict[str, Any]:
    try:
        job = manager.complete_chunked_upload(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_public_dict()


@app.post("/api/upload")
async def upload_direct(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    job = manager.create_from_bytes(file.filename or "media.bin", data)
    return job.to_public_dict()


@app.post("/api/jobs/{job_id}/reference")
async def upload_reference(job_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty reference image")
    try:
        job = manager.save_reference_image(job_id, file.filename or "ref.png", data)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return job.to_public_dict()


@app.post("/api/jobs/{job_id}/mask")
async def upload_manual_mask(job_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty mask")
    try:
        job = manager.save_manual_mask(job_id, data)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return job.to_public_dict()


@app.post("/api/jobs/{job_id}/detect")
def detect_preview(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        job = manager.run_detect_preview(job_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_public_dict()


@app.post("/api/jobs/{job_id}/process")
def start_job(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        job = manager.start_processing(job_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_public_dict()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_public_dict()


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    q = manager.subscribe(job_id)

    async def event_stream():
        try:
            yield sse_format("state", job.to_public_dict())
            while True:
                try:
                    data = await asyncio.to_thread(q.get, True, 15.0)
                    yield sse_format("state", data)
                    if data.get("status") in ("done", "error"):
                        break
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            manager.unsubscribe(job_id, q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/jobs/{job_id}/file/{kind}")
def get_job_file(job_id: str, kind: str) -> FileResponse:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    mapping = {
        "input": job.input_path,
        "preview": job.preview_path,
        "overlay": job.overlay_path,
        "mask": job.mask_path,
        "output": job.output_path,
    }
    path = mapping.get(kind)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact '{kind}' not available")
    media_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)


@app.get("/api/jobs/{job_id}/download")
def download_output(job_id: str) -> FileResponse:
    job = manager.get(job_id)
    if job is None or job.output_path is None or not job.output_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned output not ready")
    return FileResponse(job.output_path, filename=job.output_path.name)


@app.get("/")
def serve_index() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI not built")
    return FileResponse(index_file)


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
