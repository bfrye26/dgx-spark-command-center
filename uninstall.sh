#!/usr/bin/env bash
set -euo pipefail

if command -v dgx-spark >/dev/null 2>&1; then
  dgx-spark uninstall
else
  echo "dgx-spark command not found. Removing only the command center service/runtime."
fi

systemctl --user disable --now dgx-spark-command-center.service >/dev/null 2>&1 || true
rm -f "$HOME/.config/systemd/user/dgx-spark-command-center.service"
systemctl --user daemon-reload >/dev/null 2>&1 || true

echo
echo "Persistent configuration and model caches were NOT deleted automatically."
echo "To remove Command Center program files:"
echo "  rm -rf ~/.local/share/dgx-spark-command-center"
echo "  rm -f ~/.local/bin/dgx-spark"
echo "To also remove Command Center configuration:"
echo "  rm -rf ~/.config/dgx-spark-command-center"
