from __future__ import annotations

import hashlib
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config, load_secrets, save_config
from .paths import DATA_DIR, CONFIG_FILE, STATE_FILE, ROOT
from .registry import Registry
from .model_library import library as model_library

BACKUP_DIR = DATA_DIR / "backups"


def _secret_metadata():
    sec = load_secrets()
    return {
        key: {
            "present": bool(value),
            "sha256": hashlib.sha256(str(value).encode("utf-8")).hexdigest() if value else "",
        }
        for key, value in sec.items()
    }


def create_backup(path: str | None = None):
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(path) if path else BACKUP_DIR / f"dgxcc-backup-{stamp}.tar.gz"
    cfg = load_config()
    reg = Registry().state
    manifest = {
        "format": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": (ROOT / "VERSION").read_text().strip(),
        "secrets": _secret_metadata(),
        "note": "Secret values are intentionally excluded. Models are inventory only, not copied.",
    }
    with tarfile.open(out, "w:gz") as tar:
        def add_json(name, data):
            payload = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        add_json("manifest.json", manifest)
        add_json("config.json", cfg)
        add_json("state.json", reg)
        try:
            add_json("model-inventory.json", model_library())
        except Exception as exc:
            add_json("model-inventory.json", {"error": str(exc)})
        if (ROOT / "manifests").exists():
            tar.add(ROOT / "manifests", arcname="manifests")
    return str(out)


def inspect_backup(path: str):
    with tarfile.open(path, "r:gz") as tar:
        member = tar.getmember("manifest.json")
        data = tar.extractfile(member).read()
        return json.loads(data)


def restore_backup(path: str, *, restore_registry=True):
    with tarfile.open(path, "r:gz") as tar:
        cfg = json.loads(tar.extractfile("config.json").read())
        save_config(cfg)
        if restore_registry:
            state = json.loads(tar.extractfile("state.json").read())
            from .util import atomic_json
            atomic_json(STATE_FILE, state)
    return "Configuration restored. Secret values and model data were not part of the backup."
