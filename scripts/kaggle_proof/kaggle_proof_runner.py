"""Headless Kaggle GPU kernel for Milestone 1 Proof-of-Process on Bilibili video."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK_DIR = Path("/kaggle/working/byemark_app")
OUT_DIR = Path("/kaggle/working/proof_output")


def locate_inputs() -> tuple[Path, Path]:
    inp = Path("/kaggle/input")
    code_root: Path | None = None
    video_path: Path | None = None

    for p in inp.rglob("bilibili-BV19naF66Ebs-720p.mp4"):
        video_path = p
        break

    for p in inp.rglob("pipeline.py"):
        if p.parent.name == "byemark":
            code_root = p.parent.parent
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

    if code_root is None or video_path is None:
        raise FileNotFoundError(
            f"Missing inputs under /kaggle/input (code_root={code_root}, video_path={video_path})"
        )
    return code_root, video_path


def main() -> int:
    code_root, video_path = locate_inputs()
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    shutil.copytree(code_root, WORK_DIR)

    print("[kaggle-proof] Installing rapidocr-onnxruntime...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "rapidocr-onnxruntime"],
        check=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proof_script = WORK_DIR / "scripts" / "prove_process.py"
    cmd = [
        sys.executable,
        str(proof_script),
        "--input",
        str(video_path),
        "--output-dir",
        str(OUT_DIR),
        "--text-prompt",
        "bilibili",
        "--engine",
        "temporal_lama",
        "--dilate",
        "5",
    ]
    print(f"[kaggle-proof] Running: {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=str(WORK_DIR))


if __name__ == "__main__":
    raise SystemExit(main())
