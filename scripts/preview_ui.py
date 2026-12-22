"""Zero-dependency local UI/UX preview server for ByeMark (Python stdlib only).

Serves web/ identically to FastAPI and stubs /api/* using real verified proof
artifacts from assets/examples/ so every interactive UI/UX state can be tested
locally without GPU dependencies.
"""

from __future__ import annotations

import json
import mimetypes
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
EXAMPLES_DIR = REPO_ROOT / "assets" / "examples"
PROOF_DEBUG = REPO_ROOT / "outputs" / "proof" / "proof_output" / "debug"

JOBS: dict[str, dict] = {}


def _demo_file(kind: str) -> Path | None:
    if kind in ("preview", "thumb"):
        for p in (EXAMPLES_DIR / "demo_before_poster.png", PROOF_DEBUG / "01_detection_overlay.png"):
            if p.exists():
                return p
    if kind == "overlay":
        for p in (PROOF_DEBUG / "01_detection_overlay.png", EXAMPLES_DIR / "demo_before_poster.png"):
            if p.exists():
                return p
    if kind == "mask":
        for p in (EXAMPLES_DIR / "mask_dilated.png", PROOF_DEBUG / "03_mask_dilated.png"):
            if p.exists():
                return p
    if kind == "input":
        for p in (EXAMPLES_DIR / "demo_before_poster.png", EXAMPLES_DIR / "demo_before.mp4"):
            if p.exists():
                return p
    if kind == "output":
        for p in (EXAMPLES_DIR / "demo_after_poster.png", EXAMPLES_DIR / "demo_after.mp4"):
            if p.exists():
                return p
    return None


class PreviewHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def _send_json(self, data: dict, status: int = 200) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html" or path.startswith("/job/"):
            self._send_file(WEB_DIR / "index.html")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            target = (WEB_DIR / rel).resolve()
            if WEB_DIR.resolve() in target.parents or target == WEB_DIR.resolve():
                self._send_file(target)
                return
            self.send_error(403)
            return

        if path == "/api/health":
            self._send_json({"status": "ok", "cuda": False, "device": "UI Preview", "max_chunk_bytes": 8 * 1024 * 1024, "terminal_synced": True})
            return

        if path == "/api/jobs":
            self._send_json({"jobs": list(JOBS.values()), "terminal_synced": True})
            return

        if path.startswith("/api/jobs/") and path.count("/") == 3:
            job_id = path.split("/")[3]
            if job_id in JOBS:
                self._send_json(JOBS[job_id])
                return
            self.send_error(404)
            return

        if path.startswith("/api/jobs/") and path.endswith("/events"):
            job_id = path.split("/")[3]
            job = JOBS.get(job_id)
            if not job:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            steps = [
                ("detect", 25, "Preview mode: simulating similarity detection"),
                ("mask", 55, "Preview mode: simulating pixel mask"),
                ("inpaint", 85, "Preview mode: simulating ROI redraw"),
                ("done", 100, "Preview complete (sample output shown)"),
            ]
            for stage, pct, msg in steps:
                job["stage"] = stage
                job["progress"] = pct
                job["message"] = msg
                if stage == "done":
                    job["status"] = "done"
                    job["output_url"] = f"/api/jobs/{job_id}/file/output"
                    job["download_url"] = f"/api/jobs/{job_id}/download"
                    job["mask_coverage_pct"] = 0.91
                payload = f"event: state\ndata: {json.dumps(job)}\n\n".encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
                time.sleep(0.35)
            return

        if path.startswith("/api/jobs/") and "/file/" in path:
            kind = path.rsplit("/file/", 1)[-1]
            target = _demo_file(kind)
            if target:
                self._send_file(target)
                return
            self.send_error(404)
            return

        if path.startswith("/api/jobs/") and path.endswith("/download"):
            target = _demo_file("output")
            if target:
                self._send_file(target)
                return
            self.send_error(404)
            return

        self.send_error(404)

    def do_PUT(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > 0:
            _ = self.rfile.read(length)
        self._send_json({"ok": True})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b"{}"

        if path == "/api/upload/init":
            data = json.loads(body.decode("utf-8", errors="ignore") or "{}")
            job_id = uuid.uuid4().hex[:10]
            fname = str(data.get("filename", "demo_before.mp4"))
            JOBS[job_id] = {
                "job_id": job_id,
                "status": "ready",
                "stage": "ready",
                "progress": 0,
                "message": f"Loaded preview ({fname})",
                "media": {
                    "filename": fname,
                    "kind": "image",
                    "width": 720,
                    "height": 1280,
                    "fps": 30.0,
                    "duration_sec": 15.86,
                    "has_audio": True,
                    "file_size": 2501441,
                },
                "detection": None,
                "mask_coverage_pct": 0.0,
                "has_reference": False,
                "preview_url": f"/api/jobs/{job_id}/file/preview",
                "overlay_url": None,
                "mask_url": None,
                "input_url": f"/api/jobs/{job_id}/file/input",
                "output_url": None,
                "download_url": None,
            }
            self._send_json(JOBS[job_id])
            return

        if path.startswith("/api/upload/") and path.endswith("/complete"):
            job_id = path.split("/")[3]
            self._send_json(JOBS.get(job_id, {}))
            return

        if path.startswith("/api/jobs/") and path.endswith("/reference"):
            job_id = path.split("/")[3]
            if job_id in JOBS:
                JOBS[job_id]["has_reference"] = True
                self._send_json(JOBS[job_id])
                return
            self.send_error(404)
            return

        if path.startswith("/api/jobs/") and path.endswith("/detect"):
            job_id = path.split("/")[3]
            job = JOBS.get(job_id)
            if not job:
                self.send_error(404)
                return
            job["overlay_url"] = f"/api/jobs/{job_id}/file/overlay"
            job["mask_url"] = f"/api/jobs/{job_id}/file/mask"
            job["mask_coverage_pct"] = 0.907
            job["detection"] = {
                "boxes": [{"x1": 11, "y1": 11, "x2": 209, "y2": 79, "score": 0.99, "label": "watermark", "source": "preview"}],
                "mode": "auto",
                "is_static": True,
            }
            self._send_json(job)
            return

        if path.startswith("/api/jobs/") and path.endswith("/process"):
            job_id = path.split("/")[3]
            job = JOBS.get(job_id)
            if not job:
                self.send_error(404)
                return
            job["status"] = "processing"
            self._send_json(job)
            return

        self.send_error(404)


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    server = ThreadingHTTPServer(("127.0.0.1", port), PreviewHandler)
    print(f"ByeMark UI preview listening at http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
