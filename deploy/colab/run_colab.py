"""Google Colab compatibility runner (requires cloning the repository via git clone).

Kaggle is the primary headless full-push target; this script provides compatibility
for Google Colab runtimes after cloning via git clone, with both Web UI (Quick Tunnel)
and manual CLI modes.

Examples (inside Google Colab terminal or single bootstrap command):
    # 1. Clone repo via git clone
    git clone https://github.com/KiyoEditz/ByeMark.git ByeMark
    cd ByeMark

    # 2a. Start Web UI + Cloudflare Quick Tunnel
    python deploy/colab/run_colab.py

    # 2b. Setup only, then run manually via CLI
    python deploy/colab/run_colab.py --manual-only
    python -m byemark run --input video.mp4 --mode auto --output video_clean.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def ensure_cloned_repo(repo_url: str, target_dir: Path) -> Path:
    """Clone the repository via git clone if not already inside a cloned checkout."""
    script_repo = Path(__file__).resolve().parent.parent.parent
    if (script_repo / "byemark" / "pipeline.py").exists() and not repo_url:
        return script_repo

    if (target_dir / "byemark" / "pipeline.py").exists():
        print(f"[colab] Using existing cloned repo at {target_dir}", flush=True)
        return target_dir

    if not repo_url:
        raise RuntimeError(
            "Colab compatibility requires cloning the repository via git clone.\n"
            "Run: git clone https://github.com/KiyoEditz/ByeMark.git ByeMark && cd ByeMark\n"
            "Or pass: python run_colab.py --repo-url https://github.com/KiyoEditz/ByeMark.git"
        )

    if not shutil.which("git"):
        raise RuntimeError("git is not installed in this environment.")

    print(f"[colab] Cloning {repo_url} into {target_dir}...", flush=True)
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(target_dir)], check=True)
    return target_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="ByeMark Google Colab compatibility runner (git clone workflow)")
    parser.add_argument("--repo-url", default="", help="Git repository URL to clone if not already inside repo")
    parser.add_argument("--dir", default="/content/ByeMark", help="Clone destination directory on Colab")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-tunnel", action="store_true", help="Serve locally without cloudflared")
    parser.add_argument(
        "--manual-only",
        action="store_true",
        help="Install dependencies only and print manual CLI commands instead of starting Web UI",
    )
    parser.add_argument("--skip-install", action="store_true", help="Skip pip install step")
    args = parser.parse_args()

    repo_root = ensure_cloned_repo(args.repo_url, Path(args.dir))

    if not args.skip_install:
        print("[colab] Installing ByeMark requirements...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", str(repo_root / "requirements.txt")],
            check=True,
        )

    if args.manual_only:
        print("\n[colab] Setup complete! Run manually using:", flush=True)
        print("  # Process a video/image directly (CLI):", flush=True)
        print("  python -m byemark run --input video.mp4 --mode auto --output video_clean.mp4", flush=True)
        print("  python -m byemark run --input video.mp4 --mode text --prompt 'bilibili' --output video_clean.mp4", flush=True)
        print("  python -m byemark run --input video.mp4 --mode image --reference logo.png --output video_clean.mp4", flush=True)
        print("\n  # Or launch the Web UI + Cloudflare Quick Tunnel manually:", flush=True)
        print(f"  python -m byemark serve --port {args.port}", flush=True)
        return 0

    cmd = [sys.executable, "-m", "byemark", "serve", "--port", str(args.port)]
    if args.no_tunnel:
        cmd.append("--no-tunnel")
    return subprocess.call(cmd, cwd=str(repo_root))


if __name__ == "__main__":
    raise SystemExit(main())
