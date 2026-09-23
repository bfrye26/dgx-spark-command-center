#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="$HOME/.local/share/dgx-spark-command-center"
VENV="$PREFIX/venv"
BIN="$HOME/.local/bin"
CFG="$HOME/.config/dgx-spark-command-center"
NONINTERACTIVE=0
[[ "${1:-}" == "--noninteractive" ]] && NONINTERACTIVE=1

mkdir -p "$PREFIX" "$BIN" "$CFG"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required on this worker." >&2
  exit 20
fi

python3 - <<'PY' || exit 21
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10 or newer is required on this worker.")
PY

if ! python3 -m venv --help >/dev/null 2>&1; then
  if sudo -n true >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y python3-venv
  else
    echo "python3-venv is missing and passwordless sudo is unavailable." >&2
    echo "On this worker run once: sudo apt-get install -y python3-venv" >&2
    exit 42
  fi
fi

if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi

"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r "$ROOT/requirements.txt"
"$VENV/bin/pip" check
ln -sfn "$ROOT/dgx-spark" "$BIN/dgx-spark"
chmod +x "$ROOT/dgx-spark" "$ROOT/pair-node.sh" "$ROOT/install-worker.sh"

VERSION="$(cat "$ROOT/VERSION" 2>/dev/null || echo unknown)"
python3 - "$CFG/worker.json" "$VERSION" <<'PY'
import json, socket, sys
from datetime import datetime, timezone
path, version = sys.argv[1], sys.argv[2]
data = {
  "managed": True,
  "role": "worker",
  "hostname": socket.gethostname(),
  "version": version,
  "installed_at": datetime.now(timezone.utc).isoformat(),
}
open(path, "w", encoding="utf-8").write(json.dumps(data, indent=2))
PY
chmod 600 "$CFG/worker.json"

echo "DGX Spark Command Center worker $VERSION is ready."
