from __future__ import annotations

from typing import Any


TOPOLOGIES = {
    "single": {"min": 1, "max": 1, "distributed": False},
    "direct-2": {"min": 2, "max": 2, "distributed": True},
    "ring": {"min": 3, "max": 8, "distributed": True},
    "switch": {"min": 2, "max": 64, "distributed": True},
    "other": {"min": 1, "max": 64, "distributed": False},
}


def analyze(cfg: dict[str, Any]) -> dict[str, Any]:
    cluster = cfg.get("cluster") or {}
    nodes = cluster.get("nodes") or []
    kind = str(cluster.get("topology") or "other")
    spec = TOPOLOGIES.get(kind, TOPOLOGIES["other"])
    count = len(nodes)
    missing = []
    for node in nodes:
        if kind != "single" and not node.get("cluster_ip"):
            missing.append(f"{node.get('name', 'unknown')}: cluster IP")
        if spec["distributed"] and not node.get("connectx_interface"):
            missing.append(f"{node.get('name', 'unknown')}: ConnectX interface")
    valid_count = spec["min"] <= count <= spec["max"]
    modes = ["independent-throughput"]
    if valid_count and not missing and spec["distributed"]:
        modes.append("ray-tensor-parallel")
        if count == 2:
            modes.extend(["tensorrt-llm-multinode", "experimental-diffusion"])
        if count in {2, 4}:
            modes.append(f"vllm-tp{count}")
    return {
        "topology": kind,
        "node_count": count,
        "valid": valid_count and not missing,
        "distributed_capable": bool(spec["distributed"] and valid_count and not missing),
        "missing": missing,
        "supported_modes": modes,
        "notes": _notes(kind, count),
    }


def _notes(kind: str, count: int) -> list[str]:
    if kind == "single":
        return ["One Spark can run one large GPU workload or multiple lightweight services within memory limits."]
    if kind == "direct-2":
        return ["Direct ConnectX supports two-node TP/MPI and independent throughput profiles."]
    if kind == "ring":
        return ["Ring layouts need per-link verification; independent placement remains the safe default."]
    if kind == "switch":
        return [f"Fabric topology recorded for {count} nodes; backend-specific TP sizes still apply."]
    return ["Unknown topology: distributed placement remains disabled until network verification succeeds."]
