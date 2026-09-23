from __future__ import annotations

import copy
import threading
from datetime import datetime, timezone
from typing import Any

from .config import load_config
from .executor import Node
from .inventory import collect_cluster
from .paths import DATA_DIR, ensure_dirs
from .util import atomic_json, load_json

RESOURCE_STATE_FILE = DATA_DIR / "resources.json"
_LOCK = threading.RLock()
_DEFAULT = {"schema": 1, "nodes": {}, "reservations": {}}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load() -> dict[str, Any]:
    ensure_dirs()
    raw = load_json(RESOURCE_STATE_FILE, {})
    state = copy.deepcopy(_DEFAULT)
    if isinstance(raw, dict):
        if isinstance(raw.get("nodes"), dict):
            state["nodes"].update(raw["nodes"])
        if isinstance(raw.get("reservations"), dict):
            state["reservations"].update(raw["reservations"])
    return state


def _save(state: dict[str, Any]) -> None:
    atomic_json(RESOURCE_STATE_FILE, state)


def set_drain(node: str, drained: bool, reason: str = "") -> dict[str, Any]:
    with _LOCK:
        state = _load()
        rec = state["nodes"].setdefault(node, {})
        rec.update({"drained": bool(drained), "drain_reason": reason.strip(), "updated_at": _now()})
        _save(state)
        return {"node": node, **rec}


def node_policy(node: str) -> dict[str, Any]:
    rec = _load()["nodes"].get(node) or {}
    return {"node": node, "drained": bool(rec.get("drained")), "drain_reason": rec.get("drain_reason") or ""}


def reserve(owner: str, node: str, *, memory_gb: float = 0, gpu_fraction: float = 0, ports: list[int] | None = None, kind: str = "workload") -> dict[str, Any]:
    if not owner or not node:
        raise ValueError("owner and node are required")
    memory_gb = max(0.0, float(memory_gb or 0))
    gpu_fraction = max(0.0, min(1.0, float(gpu_fraction or 0)))
    ports = sorted({int(p) for p in (ports or []) if 0 < int(p) < 65536})
    with _LOCK:
        state = _load()
        policy = state["nodes"].get(node) or {}
        if policy.get("drained"):
            raise RuntimeError(f"{node} is drained: {policy.get('drain_reason') or 'maintenance'}")
        # Replace the same owner's reservation atomically.
        for key in [k for k, v in state["reservations"].items() if isinstance(v, dict) and v.get("owner") == owner]:
            state["reservations"].pop(key, None)
        gpu_in_use = 0.0
        for rec in state["reservations"].values():
            if not isinstance(rec, dict) or rec.get("node") != node:
                continue
            gpu_in_use += float(rec.get("gpu_fraction") or 0)
            conflict = sorted(set(ports).intersection(rec.get("ports") or []))
            if conflict:
                raise RuntimeError(f"Port reservation conflict on {node}: {', '.join(map(str, conflict))}")
        if gpu_in_use + gpu_fraction > 1.000001:
            raise RuntimeError(f"GPU reservation would overcommit {node}: {gpu_in_use + gpu_fraction:.2f} requested in total")
        ident = f"{kind}:{owner}"
        state["reservations"][ident] = {
            "id": ident, "owner": owner, "kind": kind, "node": node,
            "memory_gb": memory_gb, "gpu_fraction": gpu_fraction, "ports": ports,
            "created_at": _now(), "updated_at": _now(),
        }
        _save(state)
        return dict(state["reservations"][ident])


def release(owner: str) -> int:
    removed = 0
    with _LOCK:
        state = _load()
        for key in list(state["reservations"]):
            rec = state["reservations"].get(key)
            if isinstance(rec, dict) and (rec.get("owner") == owner or key == owner):
                state["reservations"].pop(key, None)
                removed += 1
        if removed:
            _save(state)
    return removed


def reservations(node: str | None = None) -> list[dict[str, Any]]:
    rows = [dict(v) for v in _load()["reservations"].values() if isinstance(v, dict)]
    if node:
        rows = [r for r in rows if r.get("node") == node]
    return sorted(rows, key=lambda r: (str(r.get("node")), str(r.get("owner"))))


def _published_ports(snapshot: dict[str, Any]) -> set[int]:
    found: set[int] = set()
    import re
    for container in snapshot.get("containers") or []:
        text = str(container.get("ports") or "")
        for match in re.finditer(r"(?:0\.0\.0\.0|127\.0\.0\.1|\[::\]|:::)?(?::)?(\d+)->", text):
            try:
                found.add(int(match.group(1)))
            except ValueError:
                pass
    return found


def cluster_resources(cfg: dict[str, Any] | None = None, snapshots: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    if snapshots is None:
        user = cfg.get("cluster", {}).get("ssh_user", "")
        nodes = [Node.from_dict(item, user) for item in cfg.get("cluster", {}).get("nodes", [])]
        snapshots = collect_cluster(nodes)
    state = _load()
    by_node: dict[str, list[dict[str, Any]]] = {}
    for rec in state["reservations"].values():
        if isinstance(rec, dict):
            by_node.setdefault(str(rec.get("node") or ""), []).append(rec)
    rows = []
    for snap in snapshots:
        name = str(snap.get("name") or "")
        reserved = by_node.get(name, [])
        reserved_memory = sum(float(x.get("memory_gb") or 0) for x in reserved)
        reserved_gpu = sum(float(x.get("gpu_fraction") or 0) for x in reserved)
        gpu_services = [key for key, active in (snap.get("services") or {}).items() if active and key in {"vllm_cluster_node", "vllm_single", "comfyui", "vllm_omni", "trtllm"}]
        runtime_gpu_claim = 1.0 if gpu_services else 0.0
        effective_reserved_gpu = max(reserved_gpu, runtime_gpu_claim)
        reserved_ports = sorted({int(p) for x in reserved for p in (x.get("ports") or [])})
        memory = snap.get("memory") or {}
        available_gb = float(memory.get("available") or 0) / (1024 ** 3)
        policy = state["nodes"].get(name) or {}
        rows.append({
            "name": name,
            "reachable": bool(snap.get("reachable")),
            "runtime_ready": bool(snap.get("reachable") and snap.get("docker_usable") and snap.get("nvidia_usable")),
            "drained": bool(policy.get("drained")),
            "drain_reason": policy.get("drain_reason") or "",
            "memory_available_gb": round(available_gb, 1),
            "memory_reserved_gb": round(reserved_memory, 1),
            "memory_schedulable_gb": round(max(0.0, available_gb - reserved_memory), 1),
            "gpu_reserved_fraction": round(min(1.0, effective_reserved_gpu), 3),
            "gpu_schedulable_fraction": round(max(0.0, 1.0 - effective_reserved_gpu), 3),
            "runtime_gpu_services": gpu_services,
            "reserved_ports": reserved_ports,
            "published_ports": sorted(_published_ports(snap)),
            "reservations": [dict(x) for x in reserved],
        })
    return {"nodes": rows, "reservations": reservations(), "updated_at": _now()}


def can_fit(node_row: dict[str, Any], request: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    request = request or {}
    reasons: list[str] = []
    if not node_row.get("runtime_ready"):
        reasons.append("runtime is not ready")
    if node_row.get("drained"):
        reasons.append("node is drained")
    memory = float(request.get("memory_gb") or 0)
    gpu = float(request.get("gpu_fraction") or 0)
    if memory > float(node_row.get("memory_schedulable_gb") or 0):
        reasons.append(f"needs {memory:g} GB but only {node_row.get('memory_schedulable_gb', 0):g} GB is schedulable")
    if gpu > float(node_row.get("gpu_schedulable_fraction") or 0):
        reasons.append(f"needs {gpu:g} GPU but only {node_row.get('gpu_schedulable_fraction', 0):g} is schedulable")
    wanted_ports = {int(p) for p in request.get("ports") or []}
    conflicts = wanted_ports.intersection(set(node_row.get("reserved_ports") or []) | set(node_row.get("published_ports") or []))
    if conflicts:
        reasons.append("ports already in use: " + ", ".join(map(str, sorted(conflicts))))
    return not reasons, reasons
