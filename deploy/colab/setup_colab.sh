#!/usr/bin/env bash
# Google Colab compatibility bootstrapper (git clone workflow)
# Usage:
#   bash setup_colab.sh https://github.com/KiyoEditz/ByeMark.git [serve|manual]
set -euo pipefail

REPO_URL="${1:-}"
MODE="${2:-serve}"
TARGET_DIR="/content/ByeMark"

if [ -z "$REPO_URL" ]; then
  echo "Usage: bash setup_colab.sh https://github.com/KiyoEditz/ByeMark.git [serve|manual]"
  exit 1
fi

if [ ! -d "$TARGET_DIR/.git" ]; then
  git clone --depth 1 "$REPO_URL" "$TARGET_DIR"
else
  git -C "$TARGET_DIR" pull --ff-only
fi

cd "$TARGET_DIR"
python3 -m pip install -q -r requirements.txt

if [ "$MODE" = "manual" ]; then
  python3 deploy/colab/run_colab.py --skip-install --manual-only
else
  python3 -m byemark serve --port 8000
fi
