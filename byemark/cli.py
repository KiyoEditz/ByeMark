"""Command-line interface and interactive local guide for ByeMark."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from byemark.types import BBox, DetectionMode, InpaintEngine, MaskMode, PipelineConfig

MAIN_GUIDE = """ByeMark — Pixel-Precise Watermark Converter
=============================================

Available Commands:
  python -m byemark help [topic]   Show this guide or topic details (run, serve, kaggle, termux, colab)
  python -m byemark run            Remove watermarks from an image, GIF, or video via CLI
  python -m byemark serve          Start the Web UI server (+ Cloudflare Quick Tunnel)

1. Primary Workflow — Kaggle GPU (Full Push from Local / Android Termux)
  Deploy live Web Converter + Quick Tunnel + WS live logs + local backup sync:
    Windows:        powershell -ExecutionPolicy Bypass -File .\\deploy\\kaggle\\deploy_server.ps1
    Cross-platform: python deploy/kaggle/controller.py
    Android Termux: bash deploy/termux/start.sh

  Run Milestone 1 proof on Kaggle GPU:
    powershell -ExecutionPolicy Bypass -File .\\scripts\\run_kaggle_proof.ps1

2. Manual CLI Processing (GPU / Local with dependencies installed)
  Auto detection (temporal + OCR + OWLv2):
    python -m byemark run --input video.mp4 --mode auto --output video_clean.mp4

  Text similarity (literal text or description):
    python -m byemark run --input video.mp4 --mode text --prompt "bilibili" --output video_clean.mp4

  Reference image similarity (logo/text crop):
    python -m byemark run --input video.mp4 --mode image --reference logo.png --output video_clean.mp4

  Manual box selection (x1,y1,x2,y2):
    python -m byemark run --input photo.png --mode manual --box 10,10,210,80 --debug-dir ./debug

3. Manual Web Server Launch
  With Cloudflare Quick Tunnel (accessible from any device):
    python -m byemark serve --port 8000

  Local only (no tunnel):
    python -m byemark serve --port 8000 --no-tunnel

4. Compatibility — Google Colab (via git clone)
    git clone https://github.com/KiyoEditz/ByeMark.git ByeMark
    cd ByeMark
    python deploy/colab/run_colab.py                 # Web UI + Quick Tunnel
    python deploy/colab/run_colab.py --manual-only   # Setup only for manual CLI runs

Tip: Run `python -m byemark help <topic>` for detailed options (`run`, `serve`, `kaggle`, `termux`, `colab`).
"""

TOPIC_GUIDES: dict[str, str] = {
    "kaggle": """ByeMark — Kaggle GPU Guide (Primary, Full Push from Local)
============================================================

Prerequisites:
  - Kaggle credentials in `deploy/config/kaggle.json` (Priority 1) or `~/.kaggle/kaggle.json` (Priority 2)

1. Deploy Live Web Converter + Cloudflare Quick Tunnel + WS Live Logs + Backup Sync:
     Windows:        powershell -ExecutionPolicy Bypass -File .\\deploy\\kaggle\\deploy_server.ps1
     Cross-platform: python deploy/kaggle/controller.py

   Optional flags (PowerShell / Python):
     -IdleMinutes 30    / --idle-minutes 30     Idle auto-shutdown after 30m since last job or terminal ping
     -BackupDir <path>  / --backup-dir <path>   Local backup folder (stores only original, cleaned, thumb, JSON index)
     -Detach            / --detach              Exit terminal after URL prints (disables WS logs/backup hydration)
     -NoRelay           / --no-relay            Skip ephemeral ntfy.sh relay (read URL from Kaggle logs instead)
     -SkipWaitUrl       / --skip-wait-url       Push and exit immediately without waiting for boot
   Press Ctrl+C in the attached terminal to shut down the Kaggle GPU kernel immediately.

2. Run Headless Batch Proof on Sample Video:
     powershell -ExecutionPolicy Bypass -File .\\scripts\\run_kaggle_proof.ps1

3. Check Status / Download Outputs Manually:
     kaggle kernels status <your-kaggle-username>/byemark-web-server
     kaggle kernels output <your-kaggle-username>/byemark-web-server -p .\\outputs\\server_logs
""",
    "termux": """ByeMark — Android Termux Portable Controller Guide
==================================================

Run Kaggle GPU sessions, stream live logs over WebSocket, and automatically back up
completed jobs (original + cleaned + thumbnail only) directly from Android Termux:

  1. Install prerequisites once:
       pkg update && pkg install -y git python
       git clone https://github.com/KiyoEditz/ByeMark.git ByeMark
       cd ByeMark
       bash deploy/termux/setup_termux.sh

  2. Place your Kaggle credentials in `deploy/config/kaggle.json` (Priority 1)
     or `~/.kaggle/kaggle.json` (Priority 2).

  3. Start Kaggle GPU session + WebSocket live logs + auto-backup:
       bash deploy/termux/start.sh

     - Acquires `termux-wake-lock` automatically while attached and releases it on exit.
     - Saves backups to `~/storage/downloads/ByeMark` (when `termux-setup-storage` is enabled)
       or `./backups` otherwise.
     - Press Ctrl+C anytime to shut down the remote Kaggle GPU immediately.
""",
    "colab": """ByeMark — Google Colab Compatibility Guide (git clone)
========================================================

Google Colab is supported for compatibility by cloning the repository via `git clone`:

  git clone https://github.com/KiyoEditz/ByeMark.git ByeMark
  cd ByeMark

  # Option A: Launch Web UI + Cloudflare Quick Tunnel
  python deploy/colab/run_colab.py

  # Option B: Install dependencies only, then run CLI manually
  python deploy/colab/run_colab.py --manual-only
  python -m byemark run --input video.mp4 --mode auto --output video_clean.mp4

One-command bash helper:
  bash deploy/colab/setup_colab.sh https://github.com/KiyoEditz/ByeMark.git serve
  bash deploy/colab/setup_colab.sh https://github.com/KiyoEditz/ByeMark.git manual
""",
}


class FriendlyArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that displays a clean guide instead of a harsh error trace."""

    def error(self, message: str) -> None:
        print(f"Note: {message}\n")
        if self.prog == "byemark":
            print(MAIN_GUIDE)
        else:
            self.print_help()
        raise SystemExit(0)


def _missing_packages(modules: list[str]) -> list[str]:
    return [m for m in modules if importlib.util.find_spec(m) is None]


def _print_local_runtime_guide(command_name: str, missing: list[str]) -> int:
    print(f"ByeMark `{command_name}` requires runtime packages not installed in this local Python:")
    print(f"  Missing modules: {', '.join(missing)}\n")
    print("Recommended (Cloud GPU — Kaggle Full Push from Local):")
    print("  Deploy Web UI + Quick Tunnel:")
    print("    powershell -ExecutionPolicy Bypass -File .\\deploy\\kaggle\\deploy_server.ps1")
    print("  Run proof / batch on Kaggle GPU:")
    print("    powershell -ExecutionPolicy Bypass -File .\\scripts\\run_kaggle_proof.ps1\n")
    print("Or install dependencies in a Python 3.10-3.12 environment to run locally:")
    print("  pip install -r requirements.txt\n")
    print("Run `python -m byemark help` to view all available workflows.")
    return 0


def _parse_boxes(raw: list[str]) -> list[BBox]:
    boxes: list[BBox] = []
    for item in raw:
        parts = [p.strip() for p in item.split(",")]
        if len(parts) != 4:
            raise ValueError(f"Invalid box '{item}'. Expected format: x1,y1,x2,y2")
        x1, y1, x2, y2 = (int(v) for v in parts)
        boxes.append(BBox(x1=x1, y1=y1, x2=x2, y2=y2, score=1.0, label="manual", source="cli"))
    return boxes


def _cmd_run(args: argparse.Namespace) -> int:
    if not args.input:
        print("Note: --input is required to process a media file.\n")
        print("Examples:")
        print("  python -m byemark run --input bilibili-BV19naF66Ebs-720p.mp4 --mode auto")
        print("  python -m byemark run --input bilibili-BV19naF66Ebs-720p.mp4 --mode text --prompt \"bilibili\"")
        print("  python -m byemark run --input bilibili-BV19naF66Ebs-720p.mp4 --mode image --reference logo.png")
        print("\nRun `python -m byemark help run` for all options.")
        return 0

    missing = _missing_packages(["cv2", "PIL", "numpy"])
    if missing:
        return _print_local_runtime_guide("run", missing)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Note: Input file not found: {input_path}")
        print("Provide a valid path to an image, GIF, or video (e.g., --input bilibili-BV19naF66Ebs-720p.mp4).")
        return 0

    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(f"{input_path.stem}_clean{input_path.suffix}")
    )
    debug_dir = Path(args.debug_dir) if args.debug_dir else None

    try:
        boxes = _parse_boxes(args.box or [])
    except ValueError as exc:
        print(f"Note: {exc}")
        return 0

    cfg = PipelineConfig(
        mode=DetectionMode(args.mode),
        text_prompt=args.prompt or "",
        reference_image_path=Path(args.reference) if args.reference else None,
        manual_boxes=boxes,
        mask_mode=MaskMode(args.mask_mode),
        engine=InpaintEngine(args.engine),
        dilate_px=args.dilate,
        feather_px=args.feather,
        similarity_threshold=args.threshold,
        save_debug=debug_dir is not None,
        device=args.device,
    )

    from byemark.pipeline import ByeMarkPipeline

    pipe = ByeMarkPipeline(device=args.device)

    def on_progress(stage: str, pct: float, msg: str) -> None:
        print(f"[{stage}] {pct:5.1f}% - {msg}", flush=True)

    result = pipe.process(
        input_path=input_path,
        output_path=output_path,
        config=cfg,
        debug_dir=debug_dir,
        on_progress=on_progress,
    )

    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    missing = _missing_packages(["fastapi", "uvicorn"])
    if missing:
        return _print_local_runtime_guide("serve", missing)

    repo_root = Path(__file__).resolve().parent.parent
    launch_script = repo_root / "deploy" / "launch.py"
    cmd = [
        sys.executable,
        str(launch_script),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--idle-minutes",
        str(args.idle_minutes),
    ]
    if args.no_tunnel:
        cmd.append("--no-tunnel")
    if args.url_file:
        cmd.extend(["--url-file", args.url_file])
    if args.notify_url:
        cmd.extend(["--notify-url", args.notify_url])
    return subprocess.call(cmd, cwd=str(repo_root))


def build_parser() -> tuple[FriendlyArgumentParser, dict[str, argparse.ArgumentParser]]:
    parser = FriendlyArgumentParser(
        prog="byemark",
        description="ByeMark: pixel-precise watermark converter for images, GIFs, and videos.",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="store_true", help="Show the interactive ByeMark guide")
    sub = parser.add_subparsers(dest="command")

    p_help = sub.add_parser("help", help="Show interactive guide or topic help (run, serve, kaggle, termux, colab)")
    p_help.add_argument("topic", nargs="?", default="", help="Optional topic: run, serve, kaggle, termux, colab")

    p_run = sub.add_parser(
        "run",
        help="Manually process a single image, GIF, or video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_run.add_argument("--input", "-i", default="", help="Input image, GIF, or video path")
    p_run.add_argument("--output", "-o", default="", help="Output path (defaults to <stem>_clean<ext>)")
    p_run.add_argument("--mode", choices=["auto", "text", "image", "manual"], default="auto")
    p_run.add_argument("--prompt", default="", help="Watermark text or description (for --mode text)")
    p_run.add_argument("--reference", default="", help="Reference watermark crop image (for --mode image)")
    p_run.add_argument("--box", action="append", default=[], help="Manual box x1,y1,x2,y2 (repeatable)")
    p_run.add_argument("--mask-mode", choices=["hybrid", "stroke", "sam", "bbox"], default="hybrid")
    p_run.add_argument("--engine", choices=["temporal_lama", "lama", "opencv"], default="temporal_lama")
    p_run.add_argument("--dilate", type=int, default=5, help="Mask dilation in pixels (default: 5)")
    p_run.add_argument("--feather", type=int, default=3, help="Edge feathering in pixels (default: 3)")
    p_run.add_argument("--threshold", type=float, default=0.25, help="Similarity threshold 0.10-0.80 (default: 0.25)")
    p_run.add_argument("--debug-dir", default="", help="Optional directory to save debug overlays and masks")
    p_run.add_argument("--device", default="auto", help="Compute device: auto, cuda, or cpu")
    p_run.set_defaults(func=_cmd_run)

    p_srv = sub.add_parser("serve", help="Start Web UI server (with optional Cloudflare Quick Tunnel)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--no-tunnel", action="store_true", help="Serve locally without cloudflared")
    p_srv.add_argument("--url-file", default="", help="Optional file to save the active trycloudflare URL")
    p_srv.add_argument("--notify-url", default="", help="Optional webhook/ntfy URL to publish tunnel URL")
    p_srv.add_argument(
        "--idle-minutes",
        "--duration-minutes",
        dest="idle_minutes",
        type=float,
        default=0.0,
        help="Auto-stop after N idle minutes since last job or terminal ping (0 = forever)",
    )
    p_srv.set_defaults(func=_cmd_serve)

    subparsers = {"run": p_run, "serve": p_srv, "help": p_help}
    return parser, subparsers


def main(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else list(argv)
    parser, subparsers = build_parser()

    if not raw_args or raw_args[0] in ("-h", "--help"):
        print(MAIN_GUIDE)
        return 0

    args = parser.parse_args(raw_args)

    if args.command == "help":
        topic = (args.topic or "").strip().lower()
        if not topic:
            print(MAIN_GUIDE)
        elif topic in TOPIC_GUIDES:
            print(TOPIC_GUIDES[topic])
        elif topic in subparsers:
            subparsers[topic].print_help()
        else:
            print(f"Note: Unknown help topic '{topic}'. Available topics: run, serve, kaggle, termux, colab\n")
            print(MAIN_GUIDE)
        return 0

    if not args.command or not hasattr(args, "func"):
        print(MAIN_GUIDE)
        return 0

    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
