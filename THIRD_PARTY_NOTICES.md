# Third-Party Notices

ByeMark's original source code, web interface, and deployment scripts are licensed under **All Rights Reserved** (see `LICENSE`).

ByeMark does **not** bundle third-party model weights or copyleft binaries in this repository. External libraries, CLI tools, and pre-trained models are installed or downloaded separately at runtime and remain governed by their respective licenses below.

## Pre-Trained AI Models (Downloaded at Runtime)

| Model | Source / Maintainer | License | Notes |
| :--- | :--- | :--- | :--- |
| **OWLv2** (`google/owlv2-base-patch16-ensemble`) | Google Research / Hugging Face | Apache-2.0 | Open-vocabulary text & image-guided detection |
| **SAM 2.1 / SAM** (`facebook/sam2.1-hiera-small`, `facebook/sam-vit-base`) | Meta AI / Hugging Face | Apache-2.0 | Box-prompted segmentation |
| **Big-LaMa** (`big-lama.pt`) | `advimman/lama`, `enesmsahin/simple-lama-inpainting` | Apache-2.0 | Code under Apache-2.0; review upstream training dataset terms (Places2) before commercial deployment |
| **RapidOCR** (`rapidocr-onnxruntime`) | RapidAI / PaddleOCR ONNX | Apache-2.0 | Text detection & recognition for literal text similarity |

## Python Libraries (Installed via pip)

| Package | License |
| :--- | :--- |
| `torch`, `torchvision` | BSD-3-Clause |
| `transformers`, `accelerate` | Apache-2.0 |
| `opencv-python-headless` | Apache-2.0 |
| `numpy`, `scipy` | BSD-3-Clause |
| `pillow` | HPND / MIT-CMU |
| `fastapi` | MIT |
| `uvicorn` | BSD-3-Clause |
| `python-multipart` | Apache-2.0 |
| `requests` | Apache-2.0 |

## External CLI Tools & Fonts

| Component | License | Integration |
| :--- | :--- | :--- |
| **FFmpeg / FFprobe** | LGPL v2.1+ / GPL v2+ (varies by user build) | Executed strictly as an external system CLI subprocess (`subprocess.Popen`); not linked or distributed |
| **cloudflared** | Apache-2.0 | Downloaded dynamically at runtime on Kaggle/Colab for Quick Tunnel |
| **Host Grotesk** & **Atkinson Hyperlegible Mono** | SIL Open Font License (OFL-1.1) | Loaded via Google Fonts stylesheet in `web/index.html` |
