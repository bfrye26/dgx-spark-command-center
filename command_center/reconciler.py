from __future__ import annotations

import threading
from datetime import datetime, timezone

from .config import load_config
from .executor import Node
from .inventory import collect_cluster
from .job_queue import requeue_node_jobs
from .registry import Registry

_THREAD: threading.Thread | None = None
_STOP = threading.Event()


def reconcile_once():
    cfg = load_config()
    recovery = cfg.get("recovery") or {}
    user = cfg.get("cluster", {}).get("ssh_user", "")
    nodes = [Node.from_dict(item, user) for item in cfg.get("cluster", {}).get("nodes", [])]
    snapshots = collect_cluster(nodes)
    reg = Registry()
    health = reg.state.setdefault("node_health", {})
    events = []
    threshold = max(1, int(recovery.get("repair_after_failures") or 3))
    by_name = {node.name: node for node in nodes}
    for snap in snapshots:
        name = snap.get("name")
        previous = dict(health.get(name) or {})
        reachable = bool(snap.get("reachable"))
        runtime_ready = reachable and bool(snap.get("docker_usable")) and bool(snap.get("nvidia_usable"))
        failures = 0 if runtime_ready else int(previous.get("consecutive_failures") or 0) + 1
        status = "ready" if runtime_ready else "degraded" if reachable else "unavailable"
        health[name] = {
            "status": status,
            "reachable": reachable,
            "docker_usable": bool(snap.get("docker_usable")),
            "nvidia_usable": bool(snap.get("nvidia_usable")),
            "consecutive_failures": failures,
            "last_seen": datetime.now(timezone.utc).isoformat() if reachable else previous.get("last_seen"),
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "command_center_version": (snap.get("command_center") or {}).get("version"),
        }
        if not runtime_ready and previous.get("status") == "ready":
            requeued = requeue_node_jobs(name)
            events.append({"node": name, "event": "lost" if not reachable else "runtime_degraded", "requeued_jobs": requeued})
        if runtime_ready and previous.get("status") in {"unavailable", "degraded"}:
            events.append({"node": name, "event": "returned"})
        if not runtime_ready and failures == threshold and recovery.get("enabled", True):
            node = by_name.get(name)
            if node and not node.local:
                try:
                    from .workers import bootstrap_worker
                    bootstrap_worker(node, force=True)
                    events.append({"node": name, "event": "repair_succeeded"})
                except Exception as exc:
                    events.append({"node": name, "event": "repair_failed", "error": str(exc)})
    reg.save()
    for event in events:
        reg.event("reconcile", event)
    return {"nodes": health, "events": events}


def _loop():
    while not _STOP.is_set():
        try:
            cfg = load_config()
            if cfg.get("recovery", {}).get("enabled", True):
                reconcile_once()
            interval = max(10, int(cfg.get("recovery", {}).get("scan_interval_seconds") or 30))
        except Exception:
            interval = 30
        _STOP.wait(interval)


def start():
    global _THREAD
    if _THREAD and _THREAD.is_alive():
        return
    _STOP.clear()
    _THREAD = threading.Thread(target=_loop, name="dgxcc-reconciler", daemon=True)
    _THREAD.start()


def stop():
    _STOP.set()
