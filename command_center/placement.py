from __future__ import annotations

from typing import Any

from .config import load_config
from .executor import Node
from .inventory import collect_cluster
from .model_library import library as model_library


def score_nodes(
    manifest: dict[str, Any],
    snapshots: list[dict[str, Any]],
    model_rows: list[dict[str, Any]],
    busy_nodes: set[str] | None = None,
    resource_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    busy_nodes = busy_nodes or set()
    wanted_models = set(manifest.get("models") or [])
    resource_by_node = {str(x.get("name") or ""): x for x in (resource_rows or [])}
    request = dict(manifest.get("resources") or {})
    if "gpu_fraction" not in request and str(manifest.get("handler") or "") in {"native_qwen_single", "native_vllm", "native_omni", "native_comfyui", "native_qwen_comfyui"}:
        request["gpu_fraction"] = 1.0
    cached = {(row.get("node"), row.get("id")) for row in model_rows}
    ranked = []
    for snap in snapshots:
        name = str(snap.get("name") or "")
        reasons = []
        penalties = []
        score = 0.0
        eligible = bool(snap.get("reachable"))
        if eligible:
            score += 100
            reasons.append("node is reachable")
        else:
            penalties.append("node is offline")
        cached_count = sum((name, model) in cached for model in wanted_models)
        if wanted_models and cached_count == len(wanted_models):
            score += 45
            reasons.append("all required models are cached")
        elif cached_count:
            score += 15
            reasons.append(f"{cached_count} required model cache(s) present")
        memory = snap.get("memory") or {}
        available_gb = float(memory.get("available") or 0) / (1024 ** 3)
        score += min(30.0, available_gb / 4)
        if available_gb:
            reasons.append(f"{available_gb:.0f} GB memory available")
        gpu = snap.get("gpu") or {}
        utilization = float(gpu.get("utilization_pct") or 0)
        score += max(0.0, 20.0 - utilization / 5)
        reasons.append(f"GPU utilization is {utilization:.0f}%")
        gpu_services = [
            key for key, active in (snap.get("services") or {}).items()
            if active and key in {"vllm_cluster_node", "vllm_single", "comfyui", "vllm_omni", "trtllm"}
        ]
        if gpu_services:
            score -= 60
            penalties.append("active GPU workload: " + ", ".join(gpu_services))
            if float(request.get("gpu_fraction") or 0) > 0:
                eligible = False
        else:
            reasons.append("no managed GPU workload is active")
        if name in busy_nodes:
            score -= 35
            penalties.append("node already has a running queue item")
        resource = resource_by_node.get(name)
        if resource:
            if resource.get("drained"):
                eligible = False
                penalties.append("node is drained" + ((": " + str(resource.get("drain_reason"))) if resource.get("drain_reason") else ""))
            memory_need = float(request.get("memory_gb") or 0)
            gpu_need = float(request.get("gpu_fraction") or 0)
            if memory_need and memory_need > float(resource.get("memory_schedulable_gb") or 0):
                eligible = False
                penalties.append(f"requires {memory_need:g} GB schedulable memory")
            if gpu_need and gpu_need > float(resource.get("gpu_schedulable_fraction") or 0):
                eligible = False
                penalties.append(f"requires {gpu_need:g} GPU capacity")
            wanted_ports = set(int(p) for p in (request.get("ports") or []))
            conflicts = wanted_ports.intersection(set(resource.get("reserved_ports") or []) | set(resource.get("published_ports") or []))
            if conflicts:
                eligible = False
                penalties.append("port conflict: " + ", ".join(map(str, sorted(conflicts))))
        ranked.append({
            "node": name,
            "score": round(score, 1),
            "eligible": eligible,
            "reasons": reasons,
            "penalties": penalties,
            "memory_available_gb": round(available_gb, 1),
            "gpu_utilization_pct": utilization,
            "models_cached": cached_count,
        })
    ranked.sort(key=lambda row: (not row["eligible"], -row["score"], row["node"]))
    return ranked


def place_workload(manifest: dict[str, Any], cfg=None, busy_nodes: set[str] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    user = cfg.get("cluster", {}).get("ssh_user", "")
    nodes = [Node.from_dict(item, user) for item in cfg.get("cluster", {}).get("nodes", [])]
    snapshots = collect_cluster(nodes)
    try:
        rows = model_library(cfg)
    except Exception:
        rows = []
    try:
        from .resources import cluster_resources
        resource_rows = cluster_resources(cfg, snapshots).get("nodes", [])
    except Exception:
        resource_rows = []
    ranked = score_nodes(manifest, snapshots, rows, busy_nodes, resource_rows)
    selected = next((row for row in ranked if row["eligible"]), None)
    return {
        "selected": selected,
        "candidates": ranked,
        "workload": manifest.get("id"),
    }
