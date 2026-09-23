from __future__ import annotations

import json
import shlex
import threading
from datetime import datetime, timezone
from functools import lru_cache

from .paths import ROOT, RUNTIME_PINS_FILE
from .util import atomic_json, load_json

_PINS_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def versions() -> dict:
    path = ROOT / "BACKEND_VERSIONS.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError("BACKEND_VERSIONS.json must contain an object")
    return data


def image(key: str) -> str:
    value = versions().get(key)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"Backend image {key!r} is not configured")
    return value


def mutable_images() -> list[str]:
    keys = versions().get("mutable_tags") or []
    return [str(key) for key in keys if isinstance(key, str)]


def capture_digest(node, key: str, image_ref: str):
    """Record the immutable image identity observed on a Spark after pull."""
    from .executor import Executor
    command = (
        "docker image inspect --format "
        "'{{json .RepoDigests}}|{{.Id}}' " + shlex.quote(image_ref)
    )
    result = Executor(node).command(command, timeout=30)
    if result.returncode != 0 or "|" not in result.stdout:
        return None
    digests_raw, image_id = result.stdout.strip().split("|", 1)
    try:
        digests = json.loads(digests_raw) or []
    except Exception:
        digests = []
    record = {
        "key": key,
        "configured_ref": image_ref,
        "repo_digests": digests,
        "image_id": image_id,
        "node": node.name,
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }
    with _PINS_LOCK:
        data = load_json(RUNTIME_PINS_FILE, {"images": {}})
        if not isinstance(data, dict):
            data = {"images": {}}
        data.setdefault("images", {})[f"{node.name}:{key}"] = record
        atomic_json(RUNTIME_PINS_FILE, data)
    return record
