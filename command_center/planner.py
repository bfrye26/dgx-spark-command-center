from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .executor import Node
from .inventory import collect_node
from .native_workloads import known_gpu_workloads

# Conservative planning estimates. They are guidance, not hard guarantees.
MODEL_ESTIMATES = {
    "Qwen/Qwen3.8-27B": {"disk_gb": 58, "ram_gb": 70, "sparks": 1},
    "Qwen/Qwen-Image-2.1": {"disk_gb": 42, "ram_gb": 80, "sparks": 1},
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers": {"disk_gb": 75, "ram_gb": 100, "sparks": 1},
    "Wan-AI/Wan2.2-I2V-A14B-Diffusers": {"disk_gb": 75, "ram_gb": 100, "sparks": 1},
    "nvidia/Qwen3-235B-A22B-FP4": {"disk_gb": 155, "ram_gb": 210, "sparks": 2},
    "nvidia/Qwen3.6-35B-A3B-NVFP4": {"disk_gb": 32, "ram_gb": 48, "sparks": 1},
    "Qwen/Qwen3.8-27B-FP8": {"disk_gb": 32, "ram_gb": 48, "sparks": 1},
    "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4": {"disk_gb": 35, "ram_gb": 54, "sparks": 1},
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4": {"disk_gb": 82, "ram_gb": 112, "sparks": 1},
    "nvidia/Llama-3.3-70B-Instruct-FP4": {"disk_gb": 48, "ram_gb": 72, "sparks": 1},
    "openai/gpt-oss-20b": {"disk_gb": 18, "ram_gb": 32, "sparks": 1},
    "Qwen/Qwen4-35B-A3B-FP8": {"disk_gb": 61, "ram_gb": 112, "sparks": 1},
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4": {"disk_gb": 20, "ram_gb": 86, "sparks": 1},
    "nvidia/Qwen3.8-Flash-Next-NVFP4": {"disk_gb": 232, "ram_gb": 200, "sparks": 2},
    "aliasocracy/Qwen4-35B-A3B-NVFP4-Hybrid-Flare-GB10-TP2": {"disk_gb": 50, "ram_gb": 180, "sparks": 2},
    "sparkarena/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-Vision-1M-FLARE": {"disk_gb": 25, "ram_gb": 128, "sparks": 2},
    "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw": {"disk_gb": 520, "ram_gb": 220, "sparks": 2},
    "Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold": {"disk_gb": 195, "ram_gb": 220, "sparks": 2},
    "nvidia/Qwen3-8B-FP4": {"disk_gb": 10, "ram_gb": 20, "sparks": 1},
}

@dataclass
class Plan:
    ok: bool
    workload: str
    node: str
    actions: list[str]
    warnings: list[str]
    conflicts: list[str]
    disk_required_gb: float
    disk_free_gb: float
    memory_total_gb: float
    sparks_required: int
    notes: list[str]

    def to_dict(self):
        return asdict(self)


def _gb(value: int | float | None) -> float:
    return round(float(value or 0) / (1024 ** 3), 1)


def plan_install(manifest: dict[str, Any], node: Node, *, cluster_size: int = 1) -> Plan:
    snap = collect_node(node)
    disk = snap.get("disk") or {}
    memory = snap.get("memory") or {}
    models = manifest.get("models") or []
    disk_required = 0.0
    memory_required = 0.0
    sparks_required = int(manifest.get("min_sparks", 1))
    notes: list[str] = []
    warnings: list[str] = []
    actions: list[str] = []

    for model in models:
        est = MODEL_ESTIMATES.get(model)
        if est:
            disk_required += float(est["disk_gb"])
            memory_required = max(memory_required, float(est["ram_gb"]))
            sparks_required = max(sparks_required, int(est["sparks"]))
        else:
            notes.append(f"No built-in size estimate for {model}; free-space check is incomplete.")

    free_gb = _gb(disk.get("available"))
    total_mem_gb = _gb(memory.get("total"))
    conflicts = known_gpu_workloads(node) if snap.get("reachable") else []

    if conflicts:
        actions.append("Stop conflicting GPU workload(s): " + ", ".join(conflicts))
    actions.append(f"Install/verify backend: {', '.join(manifest.get('backends', [])) or 'workload runtime'}")
    if models:
        actions.append("Download/verify model cache: " + ", ".join(models))
    actions.append("Start workload and verify health endpoint")

    ok = bool(snap.get("reachable"))
    if not snap.get("reachable"):
        warnings.append("Node is not reachable from the controller.")
        ok = False
    if disk_required and free_gb and free_gb < disk_required * 1.15:
        warnings.append(
            f"Low disk headroom: estimated {disk_required:.0f} GB download, {free_gb:.0f} GB free."
        )
        ok = False
    if sparks_required > cluster_size:
        warnings.append(f"This workload needs at least {sparks_required} Spark(s), but only {cluster_size} are configured.")
        ok = False
    if memory_required and total_mem_gb and memory_required > total_mem_gb and sparks_required <= 1:
        warnings.append(
            f"Estimated memory requirement ({memory_required:.0f} GB) exceeds this Spark's {total_mem_gb:.0f} GB."
        )
        ok = False

    if manifest.get("maturity") in {"candidate", "experimental"}:
        warnings.append("This recipe is not verified on this topology; treat it as experimental.")

    return Plan(
        ok=ok,
        workload=manifest.get("id", "unknown"),
        node=node.name,
        actions=actions,
        warnings=warnings,
        conflicts=conflicts,
        disk_required_gb=round(disk_required, 1),
        disk_free_gb=free_gb,
        memory_total_gb=total_mem_gb,
        sparks_required=sparks_required,
        notes=notes,
    )


def cluster_plan(manifest: dict[str, Any], nodes: list[Node]) -> dict[str, Any]:
    return {
        "workload": manifest.get("id"),
        "cluster_size": len(nodes),
        "nodes": [plan_install(manifest, n, cluster_size=len(nodes)).to_dict() for n in nodes],
    }
