"""Unified headless launcher for Kaggle, Google Colab, and Linux/Windows servers.

Starts the FastAPI + Web UI server on localhost and exposes it via a Cloudflare
Quick Tunnel (*.trycloudflare.com) so any phone, tablet, or desktop can access it.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

CLOUDFLARED_LINUX_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
TUNNEL_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def ensure_cloudflared() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    if platform.system().lower() != "linux":
        raise RuntimeError(
            "cloudflared not found in PATH. Install it from https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
        )

    target = Path("/tmp/cloudflared")
    if not target.exists() or target.stat().st_size < 1_000_000:
        print("[launch] Downloading cloudflared-linux-amd64...", flush=True)
        urllib.request.urlretrieve(CLOUDFLARED_LINUX_URL, target)
        target.chmod(target.stat().st_mode | stat.S_IEXEC)
    return str(target)


def wait_for_health(port: int, timeout_sec: float = 45.0) -> bool:
    url = f"http://127.0.0.1:{port}/api/health"
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch ByeMark Web UI + Cloudflare Quick Tunnel")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-tunnel", action="store_true", help="Run local FastAPI server without cloudflared")
    parser.add_argument("--url-file", default="", help="Optional path to save the active trycloudflare URL")
    parser.add_argument("--notify-url", default="", help="Optional HTTP POST URL (e.g. ntfy.sh topic) to publish the live QuickTunnel URL")
    parser.add_argument("--duration-minutes", type=float, default=30.0, help="Auto-stop after N minutes (0 = forever; default: 30)")
    parser.add_argument("--shutdown-token", default="", help="Optional secret token enabling remote Ctrl+C shutdown & heartbeat")
    parser.add_argument("--heartbeat-timeout-sec", type=float, default=0.0, help="Auto-shutdown if no local terminal heartbeat arrives for N seconds (0 = disabled)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    ctrl_dir = Path("/tmp/byemark_ctrl") if platform.system().lower() == "linux" else (repo_root / ".byemark_ctrl")
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    shutdown_flag = ctrl_dir / "shutdown.flag"
    heartbeat_file = ctrl_dir / "heartbeat.ts"
    shutdown_flag.unlink(missing_ok=True)
    heartbeat_file.unlink(missing_ok=True)
    if args.shutdown_token:
        env["BYEMARK_SHUTDOWN_TOKEN"] = args.shutdown_token
        env["BYEMARK_CONTROL_DIR"] = str(ctrl_dir)

    server_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "server.app:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--log-level",
        "info",
    ]
    print(f"[launch] Starting ByeMark server on http://{args.host}:{args.port}", flush=True)
    server_proc = subprocess.Popen(server_cmd, cwd=str(repo_root), env=env)

    tunnel_proc: subprocess.Popen | None = None

    def cleanup(*_args) -> None:
        for p in (tunnel_proc, server_proc):
            if p is not None and p.poll() is None:
                p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    if not wait_for_health(args.port):
        print("[launch] Server failed to start within timeout.", file=sys.stderr, flush=True)
        cleanup()
        return 1

    print(f"[launch] Local server healthy at http://127.0.0.1:{args.port}", flush=True)

    if not args.no_tunnel:
        cf_bin = ensure_cloudflared()
        tunnel_cmd = [
            cf_bin,
            "tunnel",
            "--url",
            f"http://127.0.0.1:{args.port}",
            "--no-autoupdate",
        ]
        print("[launch] Opening Cloudflare Quick Tunnel...", flush=True)
        tunnel_proc = subprocess.Popen(
            tunnel_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        public_url: list[str] = []
        url_ready = threading.Event()

        def _drain_tunnel_output(pipe) -> None:
            for line in pipe:
                if not url_ready.is_set():
                    m = TUNNEL_URL_RE.search(line)
                    if m:
                        url = m.group(0)
                        public_url.append(url)
                        print("=" * 64, flush=True)
                        print(f"BYEMARK LIVE URL: {url}", flush=True)
                        print("=" * 64, flush=True)
                        if args.url_file:
                            Path(args.url_file).write_text(url + "\n", encoding="utf-8")
                        if args.notify_url:
                            try:
                                req = urllib.request.Request(
                                    args.notify_url,
                                    data=url.encode("utf-8"),
                                    headers={"Title": "ByeMark Live URL"},
                                    method="POST",
                                )
                                urllib.request.urlopen(req, timeout=10.0).read()
                                print("[launch] Published QuickTunnel URL to notify endpoint.", flush=True)
                            except Exception as exc:
                                print(f"[launch] Warning: failed to publish notify URL: {exc}", file=sys.stderr, flush=True)
                        url_ready.set()

        assert tunnel_proc.stdout is not None
        drain_thread = threading.Thread(
            target=_drain_tunnel_output,
            args=(tunnel_proc.stdout,),
            daemon=True,
        )
        drain_thread.start()
        if not url_ready.wait(timeout=60.0):
            print("[launch] Timed out waiting for trycloudflare URL.", file=sys.stderr, flush=True)

    start_mon = time.time()
    end_time = start_mon + args.duration_minutes * 60.0 if args.duration_minutes > 0 else None
    hb_timeout = float(args.heartbeat_timeout_sec or 0.0)
    hb_grace_until = start_mon + max(120.0, hb_timeout)

    if args.duration_minutes > 0:
        print(f"[launch] Auto-shutdown timer armed: {args.duration_minutes:.0f} min", flush=True)
    if hb_timeout > 0:
        print(f"[launch] Terminal disconnect watchdog armed: {hb_timeout:.0f}s heartbeat timeout", flush=True)

    try:
        while server_proc.poll() is None:
            now = time.time()
            if shutdown_flag.exists():
                print("[launch] Remote shutdown requested (Ctrl+C from local terminal). Stopping cleanly...", flush=True)
                break
            if end_time is not None and now >= end_time:
                print(f"[launch] Auto-shutdown timer ({args.duration_minutes:.0f}m) reached. Stopping cleanly...", flush=True)
                break
            if hb_timeout > 0:
                if heartbeat_file.exists():
                    try:
                        last_hb = float(heartbeat_file.read_text(encoding="utf-8").strip())
                    except Exception:
                        last_hb = now
                    if (now - last_hb) > hb_timeout:
                        print(f"[launch] Local terminal disconnected (no heartbeat for {hb_timeout:.0f}s). Stopping to save GPU quota...", flush=True)
                        break
                elif now >= hb_grace_until:
                    print("[launch] No initial terminal heartbeat received within grace window. Stopping to save GPU quota...", flush=True)
                    break
            time.sleep(1.5)
    finally:
        for p in (tunnel_proc, server_proc):
            if p is not None and p.poll() is None:
                p.terminate()
        for p in (tunnel_proc, server_proc):
            if p is not None:
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()
        shutdown_flag.unlink(missing_ok=True)
        heartbeat_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
