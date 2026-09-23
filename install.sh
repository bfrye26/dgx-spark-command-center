#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERSION="$(cat "$ROOT/VERSION" 2>/dev/null || printf 'unknown')"
PREFIX="$HOME/.local/share/dgx-spark-command-center"
APP="$PREFIX/app"
NEXT="$PREFIX/app.next"
PREV="$PREFIX/app.previous"
VENV="$PREFIX/venv"
BIN="$HOME/.local/bin"
UNIT_DIR="$HOME/.config/systemd/user"
UNIT="$UNIT_DIR/dgx-spark-command-center.service"
GATEWAY_UNIT="$UNIT_DIR/dgx-spark-gateway.service"
NONINTERACTIVE=0
ASSUME_YES=0
CHECK_ONLY=0
SKIP_HARDWARE=0
SWAPPED=0

for arg in "$@"; do
  case "$arg" in
    --noninteractive) NONINTERACTIVE=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    --check-only) CHECK_ONLY=1 ;;
    --skip-hardware-check) SKIP_HARDWARE=1 ;;
    *) echo "Unknown installer option: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '%s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

rollback() {
  code=$?
  if [[ $code -ne 0 && $SWAPPED -eq 1 ]]; then
    say "Installation failed; restoring the previous Command Center application."
    rm -rf -- "$APP"
    if [[ -d "$PREV" ]]; then mv -- "$PREV" "$APP"; fi
  fi
  exit "$code"
}
trap rollback EXIT

say "DGX Spark Command Center $VERSION"
say "Preflight checks do not stop existing AI workloads."
say

have python3 || fail "Python 3.10 or newer is required."
python3 - <<'PY' || exit 1
import sys
if sys.version_info < (3, 10):
    raise SystemExit("ERROR: Python 3.10 or newer is required.")
print(f"PASS  Python {sys.version.split()[0]}")
PY

if [[ $SKIP_HARDWARE -eq 0 ]]; then
  for command in docker nvidia-smi git curl ssh systemctl; do
    if have "$command"; then say "PASS  $command"; else fail "$command is required before installation."; fi
  done
  docker info >/dev/null 2>&1 || fail "Docker is installed but not usable by this user. Add the user to the docker group and reconnect."
  nvidia-smi -L >/dev/null 2>&1 || fail "The NVIDIA GPU/driver is not available."
  free_kb="$(df -Pk "$HOME" | awk 'NR==2 {print $4}')"
  if [[ -n "$free_kb" && "$free_kb" -lt 10485760 ]]; then
    fail "At least 10 GB of free home-directory storage is required for the controller runtime."
  fi
fi

if [[ $CHECK_ONLY -eq 1 ]]; then
  say "Preflight complete. No files were changed."
  exit 0
fi

mkdir -p "$PREFIX" "$BIN" "$UNIT_DIR"
if ! python3 -m venv --help >/dev/null 2>&1; then
  if [[ $NONINTERACTIVE -eq 1 ]] && ! sudo -n true >/dev/null 2>&1; then
    fail "python3-venv is missing and noninteractive sudo is unavailable. Run: sudo apt-get install -y python3-venv"
  fi
  say "Installing python3-venv..."
  sudo apt-get update
  sudo apt-get install -y python3-venv
fi

if [[ ! -d "$VENV" ]]; then python3 -m venv "$VENV"; fi
"$VENV/bin/pip" install --disable-pip-version-check --upgrade pip
"$VENV/bin/pip" install --disable-pip-version-check -r "$ROOT/requirements.txt"
"$VENV/bin/pip" check

ROOT_REAL="$(readlink -f "$ROOT")"
APP_REAL="$(readlink -f "$APP" 2>/dev/null || printf '%s' "$APP")"
if [[ "$ROOT_REAL" != "$APP_REAL" ]]; then
  rm -rf -- "$NEXT"
  mkdir -p "$NEXT"
  cp -a "$ROOT/." "$NEXT/"
  chmod +x "$NEXT/install.sh" "$NEXT/install-worker.sh" "$NEXT/uninstall.sh" "$NEXT/dgx-spark" "$NEXT/pair-node.sh" "$NEXT/upgrade"
  DGXCC_ROOT="$NEXT" PYTHONPATH="$NEXT" "$VENV/bin/python" -m command_center doctor
  rm -rf -- "$PREV"
  if [[ -d "$APP" ]]; then mv -- "$APP" "$PREV"; fi
  mv -- "$NEXT" "$APP"
  SWAPPED=1
else
  chmod +x "$APP/install.sh" "$APP/install-worker.sh" "$APP/uninstall.sh" "$APP/dgx-spark" "$APP/pair-node.sh" "$APP/upgrade"
fi

ln -sfn "$APP/dgx-spark" "$BIN/dgx-spark"

# Persist security-safe bind migration before starting services. Early V4
# development builds could leave web/gateway on 0.0.0.0 without TLS; V4.2.0
# normalizes only those stale insecure values to loopback so SSH tunnels work.
DGXCC_ROOT="$APP" PYTHONPATH="$APP" "$VENV/bin/python" - <<'PYCFG'
from command_center.config import load_config, save_config
cfg = load_config()
save_config(cfg)
PYCFG

cat > "$UNIT" <<EOF
[Unit]
Description=DGX Spark Command Center Web Control Plane
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$APP
Environment=DGXCC_ROOT=$APP
ExecStart=$VENV/bin/python -m command_center web
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

cat > "$GATEWAY_UNIT" <<EOF
[Unit]
Description=DGX Spark Command Center API Gateway
After=network-online.target dgx-spark-command-center.service

[Service]
Type=simple
WorkingDirectory=$APP
Environment=DGXCC_ROOT=$APP
ExecStart=$VENV/bin/python -m command_center gateway
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload

if [[ $NONINTERACTIVE -eq 0 && -t 0 ]]; then
  if [[ $ASSUME_YES -eq 1 ]]; then ans=y; else read -r -p "Run guided cluster setup now? [Y/n]: " ans; fi
  if [[ "${ans,,}" != "n" ]]; then "$BIN/dgx-spark" setup; fi

  if [[ $ASSUME_YES -eq 1 ]]; then web=y; else read -r -p "Enable the dashboard and unified API gateway? [Y/n]: " web; fi
  if [[ "${web,,}" != "n" ]]; then
    # An existing process keeps its imported Python route table after an
    # upgrade. Enable and explicitly restart so the backend and newly copied
    # dashboard assets always come from the same release.
    systemctl --user enable dgx-spark-command-center.service
    systemctl --user restart dgx-spark-command-center.service
    gateway_enabled="$(DGXCC_ROOT="$APP" PYTHONPATH="$APP" "$VENV/bin/python" -c 'from command_center.config import load_config; print("yes" if load_config().get("gateway", {}).get("enabled", True) else "no")')"
    if [[ "$gateway_enabled" == "yes" ]]; then
      systemctl --user enable dgx-spark-gateway.service
      systemctl --user restart dgx-spark-gateway.service
    else
      systemctl --user disable --now dgx-spark-gateway.service >/dev/null 2>&1 || true
    fi
  fi
fi

if [[ $SWAPPED -eq 1 ]]; then
  rm -rf -- "$PREV"
fi
SWAPPED=0
trap - EXIT

say
say "Installed DGX Spark Command Center $VERSION."
say "CLI:       $BIN/dgx-spark"
say "Dashboard: dgx-spark dashboard info"
say "Gateway:   http://127.0.0.1:8788/v1 (default; tunnel or explicitly enable trusted-LAN access)"
if [[ ":$PATH:" != *":$BIN:"* ]]; then
  say "NOTE: Add $BIN to PATH, or start a new login shell."
fi
if have loginctl && ! loginctl show-user "$USER" -p Linger --value 2>/dev/null | grep -qx yes; then
  say "NOTE: User services may stop after logout. To keep this appliance running headlessly: sudo loginctl enable-linger $USER"
fi
