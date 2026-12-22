<div align="center">

# ByeMark

### Pixel-Precise Unwatermark Engine for Images, GIFs, and Videos

*Locate watermarks by similarity, isolate exact pixels, and redraw only what needs to go.*

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Primary-Kaggle%20GPU-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle GPU">
  <img src="https://img.shields.io/badge/Tunnel-Cloudflare%20Quick%20Tunnel-F38020?style=flat-square&logo=cloudflare&logoColor=white" alt="Cloudflare Quick Tunnel">
  <img src="https://img.shields.io/badge/Server-FastAPI%20%2B%20SSE-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Media-Image%20%7C%20GIF%20%7C%20Video-6E56CF?style=flat-square" alt="Full Visual Media">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-All%20Rights%20Reserved-D93F0B?style=flat-square" alt="All Rights Reserved"></a>
</p>

<p>
  <a href="#visual-proof">Visual Proof</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#1-primary-kaggle-gpu-full-push-from-local">Kaggle Full Push</a> •
  <a href="#android-termux-support">Termux</a> •
  <a href="#2-manual-cli--friendly-local-guide">Manual CLI</a> •
  <a href="#3-compatibility-google-colab-git-clone">Google Colab</a> •
  <a href="#python-api-example">Python API</a>
</p>

</div>

---

> **Disclaimer:** ByeMark is intended for restoring personal media, cleaning your own assets, and computer vision research. Ensure you have the legal right to edit any media you process.

## Why ByeMark?

Passing an entire image or video through an end-to-end generative model degrades sharpness, shifts colors, and wastes GPU time. **ByeMark** splits the job into three specialized stages so **99%+ of every frame stays untouched**—only the exact watermark silhouette is redrawn, and video audio is copied losslessly (`-c:a copy`).

- **Multi-Modal Similarity Detection:** Drop literal text (`"bilibili"`), a description (`"white text logo"`), a cropped reference image, draw a manual box, or leave it on **Auto**.
- **Full Visual Media Support:** Static images (`PNG`, `JPG`, `WebP`, `BMP`, `TIFF`, `AVIF`), animated images (`GIF`, animated `WebP`, `APNG`), and videos (`MP4`, `MKV`, `MOV`, `WebM`, `AVI`, `FLV`).
- **Headless Kaggle-First Workflow:** Full push straight from your local terminal to Kaggle GPU—no Kaggle notebook GUI cells required—with a live **Cloudflare Quick Tunnel** (`*.trycloudflare.com`) accessible from phones, tablets, and desktops.
- **Minimalist Light / Dark Web Converter:** Built for Cloudflare Free Tier with **8 MB chunked uploads** (bypasses the 100 MB request cap) and **SSE live progress** (bypasses the 100s timeout).

---

## Visual Proof

Verified end-to-end on a Kaggle GPU using a real `720×1280` 30 fps Bilibili video (`475` frames, `15.86s`, H.264 + AAC) with a semi-transparent top-left uploader + logo watermark (`婉O呐 bilibili`).

### 2× Zoom — Before vs. After (Top-Left Corner)

<div align="center">
  <img src="assets/examples/before_after_zoom.png" alt="Before and after 2x zoom showing clean removal of the top-left Bilibili watermark" width="760">
</div>

### Mask Precision & Untouched Exterior Verification

| Reference Crop (`Image` Mode) | Dilated Binary Mask (`0.91%` Area) | 5× Amplified Pixel Diff (`99.09%` Untouched) |
| :---: | :---: | :---: |
| <img src="assets/examples/reference_crop.png" alt="Reference crop" width="180"> | <img src="assets/examples/mask_dilated.png" alt="Dilated binary mask" width="210"> | <img src="assets/examples/pixel_diff.png" alt="Pixel difference map showing pure black exterior" width="210"> |

### Similarity Detector Benchmark (Same Video)

| Mode | Input | Detected Box `[x1, y1, x2, y2]` | Score | Mask Area | Signal Fusion |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Auto** | *(none)* | `[11, 11, 209, 79]` | `0.990` | `0.91%` | Temporal static + RapidOCR + OWLv2 |
| **Text** | `"bilibili"` | `[11, 11, 209, 79]` | `0.929` | `0.91%` | RapidOCR similarity + OWLv2 + Temporal |
| **Image** | `reference_crop.png` | `[10, 17, 208, 73]` | `0.997` | `0.87%` | Multi-scale Edge NCC + Temporal |

- **Exterior integrity:** `0.00` pre-codec pixel delta outside the watermark ROI (`42.25 dB` post-H.264 PSNR).
- **Audio & timing:** All `475` frames preserved at `30 fps` with original AAC audio copied losslessly (`-c:a copy`).
- **Cold Kaggle GPU runtime:** `83.2s` total (including first-time `big-lama.pt` download + 475 frames).

### Video Comparison (With Original Audio)

| Before (Original + Audio) | After (Cleaned by ByeMark + Original Audio) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/ebd353e0-62c8-42c4-8af5-b8643b4df3db" width="320" controls></video> | <video src="https://github.com/user-attachments/assets/d5c0bc73-1fad-48e6-af6d-ae9e76985b93" width="320" controls></video> |

---

## How It Works

```mermaid
flowchart TD
    A["Input Media (Image / GIF / Video)"] --> B{"Stage 1: Similarity Detector"}
    P["Auto / Text Prompt / Reference Crop / Manual Box"] --> B
    B -->|"Auto"| B1["Temporal Edge Persistence + RapidOCR + OWLv2"]
    B -->|"Text"| B2["RapidOCR Fuzzy Match + OWLv2 Text Similarity"]
    B -->|"Image"| B3["Multi-Scale Edge NCC + OWLv2 Visual Match"]
    B1 & B2 & B3 --> C["Stage 2: Hybrid Pixel Masking<br/>SAM 2 / SAM + Local Stroke Extraction + Elliptical Dilation"]
    C --> D["Stage 3: ROI-Only Redraw<br/>Cropped Big-LaMa + Adaptive Temporal Stabilization"]
    D --> E["Feathered Composite onto Untouched Original Frame<br/>+ FFmpeg Lossless Audio Copy (-c:a copy)"]
    E --> F["Clean Output Media"]
```

---

## 1. Primary: Kaggle GPU (Full Push from Local)

ByeMark is designed around **local-to-Kaggle headless execution**. You stay in your local terminal—no browser cells needed.

### Prerequisites
- [Kaggle CLI](https://github.com/Kaggle/kaggle-api) installed (`pip install kaggle`).
- **Account Priority System:**
  1. **Priority 1:** `deploy/config/kaggle.json` (project-local override, gitignored & excluded from uploads—great for switching Kaggle accounts seamlessly). See [deploy/config/README.md](deploy/config/README.md).
  2. **Priority 2 (Fallback):** Global Kaggle CLI account (`~/.kaggle/kaggle.json` or `KAGGLE_*` env vars) if `deploy/config/kaggle.json` is missing or unset.

### Deploy Live Web Converter + Cloudflare Quick Tunnel
```powershell
powershell -ExecutionPolicy Bypass -File .\deploy\kaggle\deploy_server.ps1
```

This single command:
1. Bundles local source (`byemark/`, `server/`, `web/`, `deploy/`, `scripts/`) into private dataset `yantimekarjaya/byemark-code`.
2. Pushes headless GPU kernel `yantimekarjaya/byemark-web-server` (`enable_gpu: true`, `enable_internet: true`).
3. Starts FastAPI + Web UI + **Cloudflare Quick Tunnel** (`*.trycloudflare.com`).
4. Prints the live public URL directly in your terminal and connects an authenticated **WebSocket Admin Agent** (`/ws/admin/agent`) providing:
   - **Live Kaggle log streaming** straight into your terminal (`wss://`).
   - **Idle-based 30-minute auto-shutdown** (`--idle-minutes 30`): counted from the latest job activity or terminal ping—never shuts down mid-job or prematurely while you're working.
   - **Instant shutdown on `Ctrl+C`** (stops the Kaggle GPU kernel within seconds).
   - **Automatic backup & on-demand sync:** Completed jobs are backed up locally into `./backups/jobs/<job_id>/` (storing **only** `original`, `cleaned`, and a small `thumb.jpg`—never intermediate frames). On subsequent Kaggle deploys, only the lightweight `jobs_index.json` + thumbnails are synced; opening any archived `/job/<id>` URL hydrates `original`/`cleaned` from your terminal on demand in 8 MB chunks.

```powershell
# Windows PowerShell (wraps deploy/kaggle/controller.py)
powershell -ExecutionPolicy Bypass -File .\deploy\kaggle\deploy_server.ps1
powershell -ExecutionPolicy Bypass -File .\deploy\kaggle\deploy_server.ps1 -IdleMinutes 30
powershell -ExecutionPolicy Bypass -File .\deploy\kaggle\deploy_server.ps1 -Detach

# Cross-platform Python (Windows, Linux, macOS, Android Termux)
python deploy/kaggle/controller.py --idle-minutes 30
```

### Android Termux Support

Carry ByeMark in your pocket—deploy Kaggle GPU, stream live logs, auto-backup finished jobs to your phone, and stop the GPU with `Ctrl+C` directly from **Termux**:

```bash
git clone https://github.com/KiyoEditz/ByeMark.git
cd ByeMark
bash deploy/termux/setup_termux.sh

# Add deploy/config/kaggle.json (Priority 1) or ~/.kaggle/kaggle.json (Priority 2), then launch:
bash deploy/termux/start.sh
```
`start.sh` automatically acquires `termux-wake-lock` while connected (released on exit) and saves backups to `~/storage/downloads/ByeMarkBackups` when Android storage is linked (`termux-setup-storage`).

### Run Headless Proof Benchmark on Kaggle GPU
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_kaggle_proof.ps1
```

---

## 2. Manual CLI & Friendly Local Guide

Running `python -m byemark` locally—even without GPU/CV dependencies installed—displays a clean interactive guide instead of crashing with raw errors.

### Built-In Help Topics
```bash
python -m byemark               # Quick-start guide with all workflows
python -m byemark help run      # Detailed CLI removal options
python -m byemark help serve    # Server & Cloudflare Quick Tunnel flags
python -m byemark help kaggle   # Kaggle full-push workflow & flags
python -m byemark help colab    # Google Colab git-clone workflow
```

### Manual Processing Examples (CLI)
```bash
# 1. Auto mode (detects static corner overlays & brand marks automatically)
python -m byemark run --input clip.mp4 --mode auto --output clip_clean.mp4

# 2. Text similarity mode (drop literal text or visual description)
python -m byemark run --input clip.mp4 --mode text --prompt "bilibili" --output clip_clean.mp4
python -m byemark run --input photo.jpg --mode text --prompt "white text watermark" --output photo_clean.jpg

# 3. Reference image similarity mode (supply a cropped screenshot of the watermark)
python -m byemark run --input clip.mp4 --mode image --reference assets/examples/reference_crop.png --output clip_clean.mp4

# 4. Manual box selection (x1,y1,x2,y2) + save visual debug overlays
python -m byemark run --input photo.png --mode manual --box 10,10,210,80 --dilate 6 --debug-dir ./debug
```

### Manual Web Server Launch
```bash
# Start Web UI + Cloudflare Quick Tunnel (accessible from any device)
python -m byemark serve --port 8000

# Localhost only (no Cloudflare tunnel)
python -m byemark serve --port 8000 --no-tunnel
```

---

## 3. Compatibility: Google Colab (`git clone`)

Google Colab is supported as a compatibility environment via `git clone`:

```bash
git clone https://github.com/KiyoEditz/ByeMark.git
cd ByeMark

# Option A: Start Web UI + Cloudflare Quick Tunnel
python deploy/colab/run_colab.py

# Option B: Install dependencies only, then run CLI manually
python deploy/colab/run_colab.py --manual-only
python -m byemark run --input clip.mp4 --mode auto --output clip_clean.mp4
```

Or run the one-step shell bootstrapper:
```bash
bash deploy/colab/setup_colab.sh https://github.com/KiyoEditz/ByeMark.git serve
bash deploy/colab/setup_colab.sh https://github.com/KiyoEditz/ByeMark.git manual
```

---

## Python API Example

```python
from pathlib import Path
from byemark.pipeline import ByeMarkPipeline
from byemark.types import DetectionMode, InpaintEngine, MaskMode, PipelineConfig

pipeline = ByeMarkPipeline(device="auto")

config = PipelineConfig(
    mode=DetectionMode.TEXT,          # AUTO | TEXT | IMAGE | MANUAL
    text_prompt="bilibili",
    mask_mode=MaskMode.HYBRID,        # HYBRID | STROKE | SAM | BBOX
    engine=InpaintEngine.TEMPORAL_LAMA,
    dilate_px=5,
    feather_px=3,
    save_debug=True,
)

result = pipeline.process(
    input_path=Path("clip.mp4"),
    output_path=Path("clip_clean.mp4"),
    config=config,
    debug_dir=Path("debug"),
)

print(f"Cleaned in {result.elapsed_sec:.1f}s | Mask coverage: {result.mask_coverage_pct:.2f}%")
```

---

## Web Converter & API Reference

The responsive Light/Dark Web UI (`web/`) works on phones, tablets, and desktops and is engineered for Cloudflare Quick Tunnel stability:

- **8 MB Chunked Uploads:** Uploads large HD videos cleanly without triggering Cloudflare's 100 MB request cap (`413`).
- **Async Jobs + SSE Streaming:** Real-time frame progress without hitting Cloudflare's 100-second HTTP timeout (`524`).
- **Per-Job URLs & History Sidebar:** Every job gets a reopenable URL (`/job/<job_id>`). The collapsible **Job History** sidebar lists previous jobs with extracted frame thumbnails and filenames, letting you navigate back to any completed job and re-download (hydrating archived media from your terminal backup on demand).
- **Interactive Workbench:** Preview source frames, inspect detected masks, drag manual boxes on canvas, compare Before/After with a split-slider (images) or synced player with switcher below video.

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Active GPU/CPU device status, chunk size, and terminal sync state |
| `/api/jobs` | `GET` | List active and archived jobs for the History sidebar |
| `/job/{job_id}` | `GET` | Direct shareable/reopenable URL for a specific job |
| `/api/upload/init` | `POST` | Initialize a chunked upload session |
| `/api/upload/{job_id}/chunk/{idx}` | `PUT` | Upload an 8 MB binary chunk |
| `/api/upload/{job_id}/complete` | `POST` | Assemble file, probe media, extract preview & thumbnail |
| `/api/jobs/{job_id}/reference` | `POST` | Upload a reference watermark crop (`image` mode) |
| `/api/jobs/{job_id}/detect` | `POST` | Dry-run Stage 1 + Stage 2 and return overlay/mask preview |
| `/api/jobs/{job_id}/process` | `POST` | Launch async Stage 3 ROI-only redraw |
| `/api/jobs/{job_id}/hydrate` | `POST` | Fetch archived `original`/`cleaned` media from connected local terminal |
| `/api/jobs/{job_id}/events` | `GET` | Live Server-Sent Events progress stream |
| `/api/jobs/{job_id}/download` | `GET` | Download cleaned image, GIF, or video |
| `/ws/admin/agent` | `WS` | Authenticated terminal WebSocket (live logs, ping, index sync, backup & hydration) |

---

## Tuning Tips

- **Leftover faint shadows or halos?** Increase `--dilate` from `5` to `7–10`.
- **Thin semi-transparent text missed by segmentation?** Keep `--mask-mode hybrid` (default) or use `--mask-mode stroke`.
- **Flickering on moving video backgrounds?** Use `--engine temporal_lama` (default) for adaptive temporal stabilization.
- **Fast local CPU smoke test?** Use `--engine opencv` to bypass PyTorch/GPU requirements.

---

## Project Structure

```text
ByeMark/
├── assets/examples/             # Verified before/after zoom, mask, and pixel-diff visuals
├── byemark/
│   ├── cli.py                   # Friendly CLI + local guide handler (`python -m byemark`)
│   ├── types.py                 # Core dataclasses (BBox, MediaInfo, PipelineConfig)
│   ├── media.py                 # Image, GIF/WebP/APNG, and FFmpeg video I/O
│   ├── detectors/               # Unified SimilarityDetector (Auto, Text, Image, Manual)
│   ├── segmenters/              # SAM 2 / SAM + stroke-aware mask refinement & dilation
│   ├── inpainters/              # ROI-only Big-LaMa + temporal stabilization
│   └── pipeline.py              # End-to-end orchestrator + visual debug exporter
├── server/
│   ├── app.py                   # FastAPI API + static Web UI on one port
│   └── jobs.py                  # 8 MB chunked uploader + async SSE job queue
├── web/                         # Minimalist responsive Light/Dark UI (Hallmark Console)
├── deploy/
│   ├── launch.py                # Server + Cloudflare Quick Tunnel launcher
│   ├── kaggle/                  # [PRIMARY] Full-push Kaggle GPU server & deploy script
│   └── colab/                   # [COMPAT] Google Colab git-clone runners
├── scripts/
│   ├── prove_process.py         # Milestone 1 proof-of-process benchmark script
│   ├── run_kaggle_proof.ps1     # End-to-end Kaggle GPU proof runner
│   └── kaggle_proof/            # Kaggle proof kernel metadata & entrypoint
├── pyproject.toml
├── requirements.txt
├── LICENSE
├── THIRD_PARTY_NOTICES.md
└── README.md
```

---

## License & Third-Party Notices

**Copyright © 2026 KiyoEditz. All Rights Reserved.**

This repository is publicly viewable, but no permission is granted to copy, modify, redistribute, or use ByeMark's original source code without prior written permission from the author. Any separately granted permission may be revoked at any time. See [LICENSE](LICENSE) for full terms.

External AI models (`OWLv2`, `SAM 2 / SAM`, `Big-LaMa`, `RapidOCR`), Python libraries, and CLI tools (`FFmpeg`, `cloudflared`) are downloaded separately at runtime and remain governed by their respective open-source licenses—see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
