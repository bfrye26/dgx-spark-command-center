from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from .paths import OPERATIONS_DB

_WORKER: threading.Thread | None = None
_STOP = threading.Event()
_WAKE = threading.Event()
_CLAIM_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conn():
    OPERATIONS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(OPERATIONS_DB, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS operations (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        label TEXT NOT NULL,
        owner TEXT NOT NULL,
        status TEXT NOT NULL,
        phase TEXT NOT NULL,
        progress INTEGER NOT NULL,
        message TEXT,
        payload TEXT NOT NULL,
        result TEXT,
        error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
        )"""
    )
    conn.commit()
    return conn


def _row(row) -> dict[str, Any]:
    value = dict(row)
    for key in ("payload", "result"):
        raw = value.get(key)
        if raw:
            try:
                value[key] = json.loads(raw)
            except Exception:
                pass
    return value


def submit(kind: str, label: str, payload: dict[str, Any] | None = None, *, owner: str = "admin"):
    ident = "op-" + uuid.uuid4().hex[:16]
    now = _now()
    with closing(_conn()) as conn:
        conn.execute(
            "INSERT INTO operations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ident, kind, label, owner, "queued", "queued", 0, "Waiting for the control plane", json.dumps(payload or {}), None, None, now, now),
        )
        conn.commit()
    _WAKE.set()
    return get(ident)


def get(ident: str):
    with closing(_conn()) as conn:
        row = conn.execute("SELECT * FROM operations WHERE id=?", (ident,)).fetchone()
    return _row(row) if row else None


def list_operations(limit: int = 100, *, owner: str | None = None):
    with closing(_conn()) as conn:
        if owner:
            rows = conn.execute(
                "SELECT * FROM operations WHERE owner=? ORDER BY created_at DESC LIMIT ?",
                (owner, limit),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM operations ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [_row(row) for row in rows]


def cancel(ident: str):
    with closing(_conn()) as conn:
        row = conn.execute("SELECT status FROM operations WHERE id=?", (ident,)).fetchone()
        if not row:
            raise KeyError(ident)
        if row["status"] not in {"queued"}:
            raise RuntimeError("Only queued operations can be cancelled safely")
        conn.execute(
            "UPDATE operations SET status='cancelled', phase='cancelled', message='Cancelled before execution', updated_at=? WHERE id=?",
            (_now(), ident),
        )
        conn.commit()
    return get(ident)


def _update(ident: str, **fields):
    fields["updated_at"] = _now()
    if "result" in fields and not isinstance(fields["result"], str):
        fields["result"] = json.dumps(fields["result"])
    keys = list(fields)
    with closing(_conn()) as conn:
        conn.execute(
            "UPDATE operations SET " + ",".join(f"{key}=?" for key in keys) + " WHERE id=?",
            [fields[key] for key in keys] + [ident],
        )
        conn.commit()


def progress(ident: str, phase: str, percent: int, message: str):
    _update(ident, phase=phase, progress=max(0, min(100, int(percent))), message=message)


def _claim():
    with _CLAIM_LOCK, _conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM operations WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
        if not row:
            conn.commit()
            return None
        conn.execute(
            "UPDATE operations SET status='running', phase='starting', progress=1, message='Starting', updated_at=? WHERE id=? AND status='queued'",
            (_now(), row["id"]),
        )
        conn.commit()
    return get(row["id"])


def _dispatch(operation: dict[str, Any]):
    ident = operation["id"]
    kind = operation["kind"]
    payload = operation.get("payload") or {}

    def report(phase, percent, message):
        progress(ident, phase, percent, message)

    if kind == "workload.install":
        from .config import load_config
        from .manifests import Catalog
        from .placement import place_workload
        from .registry import Registry
        from .workloads import WorkloadManager
        cfg = load_config()
        manifest = Catalog().workloads.get(payload.get("workload"))
        if not manifest:
            raise RuntimeError("Unknown workload")
        node = payload.get("node")
        placement = None
        if not node and int(manifest.get("min_sparks", 1)) == 1:
            report("placement", 10, "Scoring Sparks by cache, memory, utilization and queue state")
            placement = place_workload(manifest, cfg)
            selected = placement.get("selected")
            if not selected:
                raise RuntimeError("No reachable Spark is available")
            node = selected["node"]
        if manifest.get("handler") == "playbook":
            report("preparing", 25, f"Preparing guided recipe {manifest['name']} on {node or 'the controller'}")
            messages = WorkloadManager(cfg, Registry()).install(manifest, node, replace=bool(payload.get("replace")))
            report("prepared", 90, "Recipe checked out and recorded. No managed service was started.")
            return {
                "messages": messages or [],
                "node": node,
                "placement": placement,
                "kind": "recipe",
                "started_service": False,
            }
        report("installing", 25, f"Installing {manifest['name']} on {node or 'the cluster'}")
        registry = Registry()
        manager = WorkloadManager(cfg, registry)
        messages = manager.install(manifest, node, replace=bool(payload.get("replace")))
        report("verifying", 90, "Workload started; recording the verified endpoint")
        endpoints = []
        for key, rec in registry.state.get("installations", {}).items():
            if not isinstance(rec, dict) or rec.get("workload_id") != manifest.get("id"):
                continue
            if node and rec.get("node") and rec.get("node") != node:
                continue
            if rec.get("endpoint"):
                endpoints.append({"instance": key, "node": rec.get("node"), "url": rec.get("endpoint")})
        return {"messages": messages or [], "node": node, "placement": placement, "kind": "service", "started_service": True, "endpoints": endpoints}
    if kind == "workload.control":
        from .config import load_config
        from .registry import Registry
        from .workloads import WorkloadManager
        report("controlling", 35, f"Applying {payload['action']} to {payload['instance']}")
        manager = WorkloadManager(load_config(), Registry())
        messages = manager.remove_instance(payload["instance"], False) if payload["action"] == "remove" else manager.control(payload["instance"], payload["action"])
        return {"messages": messages}
    if kind == "profile.apply":
        from .profile_deployer import deploy_profile
        report("planning", 10, "Validating topology and preparing profile transition")
        result = deploy_profile(payload["profile"], creative_choice=payload.get("creative_choice"), confirm=False, rollback=True)
        return {"endpoints": result or []}
    if kind == "image-model.family-install":
        from .image_families import install_family
        report("preflight", 5, f"Checking model access and runtime requirements for {payload['family']}")
        return install_family(
            payload["node"],
            payload["family"],
            payload.get("variant") or "",
            replace=bool(payload.get("replace", False)),
            report=report,
        )
    if kind == "image-model.package-install":
        from .image_models import install_package
        report("preflight", 5, f"Preparing {payload.get('package_name') or 'image model package'} on {payload['node']}")
        return install_package(
            payload["node"], payload.get("components") or [],
            package_name=payload.get("package_name") or "Image model package",
            report=report,
        )
    if kind == "image-model.install":
        from .image_models import install_asset
        report("downloading", 10, f"Downloading {payload['source_file']} to {payload['node']}")
        result = install_asset(
            payload["node"], payload["repo"], payload["source_file"], payload["category"],
            destination_name=payload.get("destination_name") or "",
        )
        report("verifying", 90, f"Verified {result['filename']} in ComfyUI model storage")
        try:
            from .comfy_api import _OPTIONS_CACHE
            _OPTIONS_CACHE.clear()
        except Exception:
            pass
        return result
    if kind == "image-model.remove":
        from .image_models import remove_asset
        report("removing", 25, f"Removing {payload['filename']} from {payload['node']}")
        result = remove_asset(payload["node"], payload["category"], payload["filename"])
        try:
            from .comfy_api import _OPTIONS_CACHE
            _OPTIONS_CACHE.clear()
        except Exception:
            pass
        return result
    if kind == "model.download":
        from .model_library import download_model
        report("downloading", 10, f"Downloading {payload['model']} to {payload['node']}")
        return {"message": download_model(payload["node"], payload["model"])}
    if kind == "model.replicate":
        from .model_library import replicate_model
        report("replicating", 10, f"Streaming {payload['model']} between Sparks")
        return {"message": replicate_model(payload["source"], payload["target"], payload["model"])}
    if kind == "model.move":
        from .model_library import move_model
        report("moving", 10, f"Copying and verifying {payload['model']} before source cleanup")
        return {"message": move_model(payload["source"], payload["target"], payload["model"])}
    if kind == "model.remove":
        from .model_library import remove_model
        report("removing", 25, f"Removing the unused cache for {payload['model']}")
        return {"message": remove_model(payload["node"], payload["model"], force=bool(payload.get("force")))}
    if kind == "health.repair":
        from .health import repair
        report("repairing", 20, f"Running repair {payload['code']}")
        return {"messages": repair(payload["code"], payload.get("scope", ""))}
    if kind in {"workers.update", "workers.repair"}:
        from .workers import bootstrap_all
        report("workers", 10, "Updating worker runtimes in sequence")
        rows = bootstrap_all(force=True, verbose=False)
        return {"results": [{"node": n.name, "status": s.as_dict() if s else None, "error": e} for n, s, e in rows]}
    if kind == "backup.create":
        from .backup import create_backup
        report("backup", 25, "Capturing cluster configuration and resource metadata")
        return {"path": create_backup(payload.get("path"))}
    if kind == "update.apply":
        from .update_manager import apply_package
        report("updating", 5, "Validating signed package and staging controller update")
        return apply_package(payload["source"], update_workers=bool(payload.get("update_workers", True)), expected_sha256=payload.get("sha256"))
    if kind == "worker.replace":
        from .replacement import replacement_plan, replace_worker
        report("replacement", 10, "Preparing replacement worker")
        plan = replacement_plan(payload["old"], payload["new"])
        return {"plan": plan, "messages": replace_worker(payload["old"], payload["new"])}
    if kind == "benchmark.run":
        from .benchmarking import run_benchmark
        return run_benchmark(payload, report=report)
    raise RuntimeError(f"Unsupported operation kind: {kind}")


def run_one():
    operation = _claim()
    if not operation:
        return False
    try:
        result = _dispatch(operation)
        _update(operation["id"], status="completed", phase="complete", progress=100, message="Completed", result=result, error=None)
    except Exception as exc:
        _update(operation["id"], status="failed", phase="failed", message="Operation failed", error=str(exc))
    return True


def _loop():
    while not _STOP.is_set():
        if not run_one():
            _WAKE.wait(2)
            _WAKE.clear()
        else:
            time.sleep(0.05)


def start_worker():
    global _WORKER
    with closing(_conn()) as conn:
        conn.execute(
            "UPDATE operations SET status='queued', phase='recovered', message='Recovered after controller restart', updated_at=? WHERE status='running'",
            (_now(),),
        )
        conn.commit()
    if _WORKER and _WORKER.is_alive():
        return
    _STOP.clear()
    _WORKER = threading.Thread(target=_loop, name="dgxcc-operations", daemon=True)
    _WORKER.start()


def stop_worker():
    _STOP.set()
    _WAKE.set()
