"""Primary Headless Kaggle GPU Entrypoint (Full Push from Local).

Reads the private `byemark-code` dataset pushed from local, installs lightweight
runtime packages not preinstalled on Kaggle, and launches either:
- Web UI + Cloudflare Quick Tunnel (default, publishes live URL to optional notify_url)
- Manual CLI command (if runtime_config.json specifies mode == "manual")
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK_DIR = Path("/kaggle/working/byemark_app")


def locate_source() -> tuple[Path, dict]:
    inp = Path("/kaggle/input")
    code_root: Path | None = None
    runtime_cfg: dict = {}

    if inp.exists():
        for cfg_file in inp.rglob("runtime_config.json"):
            try:
                runtime_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

        for child in inp.rglob("pipeline.py"):
            if child.parent.name == "byemark":
                code_root = child.parent.parent
                break

        if code_root is None:
            for zf in inp.rglob("byemark_bundle.zip"):
                extract_dir = Path("/kaggle/working/_bundle_extract")
                if extract_dir.exists():
                    shutil.rmtree(extract_dir)
                with zipfile.ZipFile(zf, "r") as z:
                    z.extractall(extract_dir)
                code_root = extract_dir
                break

    if code_root is None:
        raise FileNotFoundError("Could not find byemark-code dataset under /kaggle/input")
    return code_root, runtime_cfg


def main() -> int:
    src, runtime_cfg = locate_source()
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    shutil.copytree(src, WORK_DIR)

    print("[kaggle] Installing lightweight runtime deps (fastapi, uvicorn, rapidocr)...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "fastapi",
            "uvicorn[standard]",
            "python-multipart",
            "rapidocr-onnxruntime",
        ],
        check=True,
    )

    os.environ["BYEMARK_DATA_DIR"] = "/kaggle/working/jobs"
    os.environ["PYTHONPATH"] = str(WORK_DIR)

    # Optional manual CLI mode via runtime_config.json
    if runtime_cfg.get("mode") == "manual" and runtime_cfg.get("cli_args"):
        cli_args = [str(a) for a in runtime_cfg["cli_args"]]
        print(f"[kaggle] Running manual CLI: python -m byemark {' '.join(cli_args)}", flush=True)
        return subprocess.call([sys.executable, "-m", "byemark", *cli_args], cwd=str(WORK_DIR))

    # Default: Web UI + Cloudflare Quick Tunnel (30-minute quota guard)
    duration_min = float(runtime_cfg.get("duration_minutes", 30))
    notify_url = str(runtime_cfg.get("notify_url", "") or "")
    shutdown_token = str(runtime_cfg.get("shutdown_token", "") or "")
    hb_timeout = float(runtime_cfg.get("heartbeat_timeout_sec", 0) or 0)

    cmd = [
        sys.executable,
        str(WORK_DIR / "deploy" / "launch.py"),
        "--port",
        "8000",
        "--url-file",
        "/kaggle/working/tunnel_url.txt",
        "--duration-minutes",
        str(duration_min),
    ]
    if notify_url:
        cmd.extend(["--notify-url", notify_url])
    if shutdown_token:
        cmd.extend(["--shutdown-token", shutdown_token])
    if hb_timeout > 0:
        cmd.extend(["--heartbeat-timeout-sec", str(hb_timeout)])

    return subprocess.call(cmd, cwd=str(WORK_DIR))


if __name__ == "__main__":
    raise SystemExit(main())
