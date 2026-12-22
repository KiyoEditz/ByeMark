"""FastAPI web server for ByeMark online converter.

Features:
- Serves responsive Web UI (SPA routing for / and /job/{job_id}) + API on one port
- 8 MB chunked uploads & SSE progress (Cloudflare Quick Tunnel resilient)
- Authenticated WebSocket Admin Agent (/ws/admin/agent):
  * Live server & pipeline log streaming to local terminal
  * Terminal job history index sync (lightweight JSON + tiny thumbnails)
  * Automatic completed-job backup notifications (original + cleaned + thumb only)
  * On-demand asset hydration when a user opens an archived job URL
  * Ping / idle activity reset & immediate Ctrl+C shutdown
"""

from __future__ import annotations

import asyncio
import hmac
import mimetypes
import os
import queue
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from server.jobs import JobManager, sse_format
from server.runtime import install_log_capture, log_hub, touch_activity, trigger_shutdown

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"

app = FastAPI(title="ByeMark Watermark Remover", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

install_log_capture()
manager = JobManager()


class AdminAgentBridge:
    """Manages the connected local terminal agent over WebSocket."""

    def __init__(self) -> None:
        self.ws: WebSocket | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._send_queue: asyncio.Queue | None = None
        self._pending_fetches: dict[str, asyncio.Future] = {}

    @property
    def connected(self) -> bool:
        return self.ws is not None and self._send_queue is not None

    def send_threadsafe(self, message: dict[str, Any]) -> None:
        if self.loop is None or self._send_queue is None:
            return
        try:
            self.loop.call_soon_threadsafe(self._send_queue.put_nowait, message)
        except Exception:
            pass

    async def request_assets(self, job_id: str, kinds: list[str], timeout: float = 180.0) -> bool:
        if not self.connected or self._send_queue is None:
            return False
        loop = asyncio.get_running_loop()
        req_id = uuid.uuid4().hex[:10]
        fut: asyncio.Future = loop.create_future()
        self._pending_fetches[req_id] = fut
        await self._send_queue.put(
            {"type": "fetch_asset", "request_id": req_id, "job_id": job_id, "kinds": kinds}
        )
        try:
            return bool(await asyncio.wait_for(fut, timeout=timeout))
        except asyncio.TimeoutError:
            log_hub.emit(f"[sync] Timed out waiting for terminal to upload {kinds} for job {job_id}", level="WARNING")
            return False
        finally:
            self._pending_fetches.pop(req_id, None)

    def resolve_fetch(self, request_id: str, ok: bool) -> None:
        fut = self._pending_fetches.get(request_id)
        if fut is not None and not fut.done():
            fut.set_result(ok)


agent_bridge = AdminAgentBridge()


def _on_job_completed(record: dict[str, Any]) -> None:
    agent_bridge.send_threadsafe({"type": "job_completed", "job": record})


manager.set_job_completed_callback(_on_job_completed)


def _check_token(token: str | None) -> bool:
    expected = os.environ.get("BYEMARK_SHUTDOWN_TOKEN", "").strip()
    if not expected or not token:
        return False
    return hmac.compare_digest(token.strip(), expected)


def _require_admin(x_shutdown_token: str | None) -> None:
    if not _check_token(x_shutdown_token):
        raise HTTPException(status_code=403, detail="Forbidden")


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
        "terminal_synced": agent_bridge.connected,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return _runtime_summary()


# --- Admin endpoints (token-authenticated) ---

@app.post("/api/admin/heartbeat")
def admin_heartbeat(x_shutdown_token: str | None = Header(default=None)) -> dict[str, Any]:
    _require_admin(x_shutdown_token)
    touch_activity("heartbeat")
    return {"ok": True}


@app.post("/api/admin/shutdown")
def admin_shutdown(x_shutdown_token: str | None = Header(default=None)) -> dict[str, Any]:
    _require_admin(x_shutdown_token)
    log_hub.emit("[admin] Remote shutdown triggered via HTTP")
    trigger_shutdown()
    return {"ok": True, "message": "Shutdown signal accepted"}


@app.post("/api/admin/sync-index")
def admin_sync_index(payload: dict[str, Any], x_shutdown_token: str | None = Header(default=None)) -> dict[str, Any]:
    _require_admin(x_shutdown_token)
    touch_activity("sync_index")
    count = manager.import_history_index(list(payload.get("jobs", [])))
    return {"ok": True, "imported": count}


@app.post("/api/admin/hydrate/{job_id}/{kind}/init")
def admin_hydrate_init(
    job_id: str,
    kind: str,
    payload: dict[str, Any],
    x_shutdown_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(x_shutdown_token)
    try:
        manager.init_hydrate_upload(
            job_id=job_id,
            kind=kind,
            filename=str(payload.get("filename", f"{kind}.bin")),
            total_chunks=int(payload.get("total_chunks", 1)),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}


@app.put("/api/admin/hydrate/{job_id}/{kind}/chunk/{chunk_index}")
async def admin_hydrate_chunk(
    job_id: str,
    kind: str,
    chunk_index: int,
    request: Request,
    x_shutdown_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(x_shutdown_token)
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Empty hydrate chunk")
    try:
        manager.save_hydrate_chunk(job_id, kind, chunk_index, data)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}


@app.post("/api/admin/hydrate/{job_id}/{kind}/complete")
def admin_hydrate_complete(
    job_id: str,
    kind: str,
    x_shutdown_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(x_shutdown_token)
    try:
        job = manager.complete_hydrate_upload(job_id, kind)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_public_dict()


@app.websocket("/ws/admin/agent")
async def ws_admin_agent(websocket: WebSocket) -> None:
    token = websocket.query_params.get("token") or websocket.headers.get("x-shutdown-token")
    if not _check_token(token):
        await websocket.close(code=4403)
        return

    await websocket.accept()
    loop = asyncio.get_running_loop()
    send_q: asyncio.Queue = asyncio.Queue(maxsize=300)
    log_q = log_hub.subscribe(loop)

    agent_bridge.ws = websocket
    agent_bridge.loop = loop
    agent_bridge._send_queue = send_q
    touch_activity("ws_connected")
    log_hub.emit("[ws] Local terminal controller connected (live logs + backup sync active)")

    # Send recent log history immediately on connect
    for entry in log_hub.history():
        try:
            await websocket.send_json(entry)
        except Exception:
            break

    async def writer_loop() -> None:
        while True:
            t_send = asyncio.create_task(send_q.get())
            t_log = asyncio.create_task(log_q.get())
            done, pending = await asyncio.wait({t_send, t_log}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            for task in done:
                msg = task.result()
                await websocket.send_json(msg)

    writer_task = asyncio.create_task(writer_loop())
    try:
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type", "")
            if mtype == "ping":
                touch_activity("ws_ping")
                await send_q.put({"type": "pong"})
            elif mtype == "sync_index":
                touch_activity("ws_sync_index")
                imported = manager.import_history_index(list(msg.get("jobs", [])))
                await send_q.put({"type": "sync_ack", "imported": imported})
            elif mtype == "fetch_done":
                agent_bridge.resolve_fetch(str(msg.get("request_id", "")), bool(msg.get("ok", True)))
            elif mtype == "shutdown":
                log_hub.emit("[ws] Shutdown command received from terminal (Ctrl+C)")
                trigger_shutdown()
                await send_q.put({"type": "shutdown_ack"})
                break
    except WebSocketDisconnect:
        log_hub.emit("[ws] Local terminal disconnected (30m idle timer remains active)")
    except Exception as exc:
        log_hub.emit(f"[ws] Terminal session closed: {exc}", level="WARNING")
    finally:
        writer_task.cancel()
        log_hub.unsubscribe(log_q)
        if agent_bridge.ws is websocket:
            agent_bridge.ws = None
            agent_bridge._send_queue = None


# --- Public Converter API ---

@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    return {"jobs": manager.list_recent(limit=50), "terminal_synced": agent_bridge.connected}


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


@app.post("/api/jobs/{job_id}/hydrate")
async def hydrate_job(job_id: str) -> dict[str, Any]:
    """Ask the connected local terminal to upload original & cleaned assets for an archived job."""
    touch_activity("hydrate_request")
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.is_hydrated:
        return job.to_public_dict()

    missing_kinds: list[str] = []
    if (job.output_path is None or not job.output_path.exists()) and job.has_backup_cleaned:
        missing_kinds.append("cleaned")
    if (job.input_path is None or not job.input_path.exists()) and job.has_backup_original:
        missing_kinds.append("original")

    if not missing_kinds:
        return job.to_public_dict()

    if not agent_bridge.connected:
        raise HTTPException(
            status_code=503,
            detail="Archived media lives on your local terminal backup. Keep the terminal controller connected to open archived jobs.",
        )

    ok = await agent_bridge.request_assets(job_id, missing_kinds)
    if not ok:
        raise HTTPException(status_code=504, detail="Local terminal could not provide the archived assets for this job.")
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
    touch_activity("file_serve")
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    mapping = {
        "input": job.input_path,
        "preview": job.preview_path,
        "thumb": job.thumb_path,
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
    touch_activity("download")
    job = manager.get(job_id)
    if job is None or job.output_path is None or not job.output_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned output not ready")
    return FileResponse(job.output_path, filename=job.output_path.name)


@app.get("/")
@app.get("/job/{job_id}")
def serve_index(job_id: str = "") -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI not built")
    return FileResponse(index_file)


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
