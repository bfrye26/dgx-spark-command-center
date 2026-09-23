from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(os.environ.get("DGXCC_ROOT") or Path(__file__).resolve().parents[1])
CONFIG_DIR = Path.home() / ".config" / "dgx-spark-command-center"
CONFIG_FILE = CONFIG_DIR / "config.json"
SECRETS_FILE = CONFIG_DIR / "secrets.json"
DATA_DIR = Path.home() / ".local" / "share" / "dgx-spark-command-center"
STATE_FILE = DATA_DIR / "state.json"
OPERATIONS_DB = DATA_DIR / "operations.db"
USERS_DB = DATA_DIR / "users.db"
BENCHMARKS_FILE = DATA_DIR / "benchmarks.json"
RUNTIME_PINS_FILE = DATA_DIR / "runtime-pins.json"
RESOURCE_STATE_FILE = DATA_DIR / "resources.json"
WORKFLOWS_DB = DATA_DIR / "workflows.db"
EVENTS_DB = DATA_DIR / "events.db"
LOG_DIR = Path.home() / ".local" / "state" / "dgx-spark-command-center" / "logs"
GENERATED_DIR = DATA_DIR / "generated"
VENV_DIR = DATA_DIR / "venv"
SYSTEMD_USER_DIR = Path.home() / ".config" / "systemd" / "user"

LEGACY_CONFIG = Path.home() / ".config" / "dgx-spark-installer" / "config.env"

def ensure_dirs() -> None:
    for p in (CONFIG_DIR, DATA_DIR, LOG_DIR, GENERATED_DIR, SYSTEMD_USER_DIR):
        p.mkdir(parents=True, exist_ok=True)
