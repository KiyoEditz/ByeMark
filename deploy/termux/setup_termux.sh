#!/data/data/com.termux/files/usr/bin/bash
# ByeMark Android Termux Setup Script
# Installs minimal portable dependencies (Python + Kaggle CLI) so you can
# deploy, stream logs, sync backups, and stop Kaggle GPU straight from your phone.
set -euo pipefail

echo "[termux] Updating Termux packages..."
pkg update -y
pkg install -y python git openssl

echo "[termux] Installing Kaggle CLI..."
python -m pip install --upgrade pip kaggle

if [ ! -d "$HOME/storage" ]; then
  echo "[termux] Tip: run 'termux-setup-storage' if you want backups stored in Android Downloads."
fi

echo ""
echo "[termux] Setup complete!"
echo "Next steps:"
echo "  1. Place your Kaggle credentials in deploy/config/kaggle.json (Priority 1)"
echo "     or ~/.kaggle/kaggle.json (Priority 2)."
echo "  2. Launch ByeMark Kaggle GPU controller:"
echo "       bash deploy/termux/start.sh"
