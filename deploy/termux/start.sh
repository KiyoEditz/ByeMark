#!/data/data/com.termux/files/usr/bin/bash
# ByeMark Android Termux Launcher
# Holds Termux wake-lock while connected so live WS log streaming, backups,
# and on-demand hydration keep running smoothly even when the phone screen dims.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
  trap 'termux-wake-unlock >/dev/null 2>&1 || true' EXIT
fi

BACKUP_DEFAULT="$REPO_ROOT/backups"
if [ -d "$HOME/storage/downloads" ]; then
  BACKUP_DEFAULT="$HOME/storage/downloads/ByeMarkBackups"
fi

echo "[termux] Starting ByeMark Kaggle Controller (backup dir: $BACKUP_DEFAULT)..."
exec python "$REPO_ROOT/deploy/kaggle/controller.py" --backup-dir "$BACKUP_DEFAULT" "$@"
