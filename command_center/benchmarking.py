from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone
from typing import Any, Callable

import requests

from .config import load_secrets
from .paths import BENCHMARKS_FILE
from .registry import Registry
from .util import atomic_json, load_json


def results():
    data = load_json(BENCHMARKS_FILE, {"runs": []})
    return data if isinstance(data, dict) else {"runs": []}


def _headers():
    key = load_secrets().get("vllm_api_key", "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def _candidates(kind: str, requested: list[str] | None = None):
    installations = Registry().state.get("installations", {})
    compatible = {
        "llm": {"chat", "coding", "large_llm"},
        "image": {"image_generation", "image_editing"},
        "video": {"video_t2v", "video_i2v"},
    }.get(kind, {kind})
    rows = []
    for ident, rec in installations.items():
        if requested and ident not in requested:
            continue
        capabilities = set(rec.get("capabilities") or [])
        workload = str(rec.get("workload_id") or "")
        if kind == "llm" and ("vllm" in workload or "trtllm" in workload):
            capabilities.add("chat")
        if kind == "image" and "image" in workload:
            capabilities.add("image_generation")
        if kind == "video" and ("wan" in workload or "video" in workload):
            capabilities.add("video_t2v")
        if rec.get("endpoint") and capabilities.intersection(compatible):
            rows.append((ident, rec))
    return rows


def _measure(kind: str, rec: dict[str, Any], prompt: str):
    endpoint = rec["endpoint"].rstrip("/")
    model = (rec.get("models") or [""])[0]
    started = time.perf_counter()
    if kind == "llm":
        base = endpoint if endpoint.endswith("/v1") else endpoint + "/v1"
        response = requests.post(
            base + "/chat/completions",
            headers=_headers(),
            json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 128},
            timeout=900,
        )
    elif kind == "image":
        base = endpoint[:-3] if endpoint.endswith("/v1") else endpoint
        response = requests.post(
            base + "/v1/images/generations",
            headers=_headers(),
            json={"model": model, "prompt": prompt, "size": "512x512", "response_format": "b64_json"},
            timeout=3600,
        )
    else:
        raise RuntimeError("Video benchmarking must be run through a completed queue job to avoid ambiguous asynchronous timing")
    response.raise_for_status()
    return round(time.perf_counter() - started, 3)


def run_benchmark(payload: dict[str, Any], report: Callable | None = None):
    kind = str(payload.get("kind") or "llm")
    iterations = max(1, min(10, int(payload.get("iterations") or 1)))
    prompt = str(payload.get("prompt") or "Respond with a concise readiness confirmation.")
    candidates = _candidates(kind, payload.get("instances"))
    if not candidates:
        raise RuntimeError(f"No healthy registered {kind} service is available to benchmark")
    rows = []
    total = len(candidates) * iterations
    completed = 0
    for ident, rec in candidates:
        durations = []
        error = None
        for _ in range(iterations):
            if report:
                report("benchmarking", 5 + int(85 * completed / max(1, total)), f"Benchmarking {ident}")
            try:
                durations.append(_measure(kind, rec, prompt))
            except Exception as exc:
                error = str(exc)
                break
            finally:
                completed += 1
        rows.append({
            "instance": ident,
            "node": rec.get("node"),
            "workload": rec.get("workload_id"),
            "model": (rec.get("models") or [None])[0],
            "mode": "distributed-acceleration" if "distributed_image" in set(rec.get("capabilities") or []) else "independent-service",
            "seconds": durations,
            "median_seconds": round(statistics.median(durations), 3) if durations else None,
            "error": error,
        })
    successful = [row for row in rows if row["median_seconds"] is not None]
    recommendation = min(successful, key=lambda row: row["median_seconds"])["instance"] if successful else None
    recommendation_detail = _recommend(kind, successful)
    run = {
        "id": "bench-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "kind": kind,
        "iterations": iterations,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "results": rows,
        "recommended_instance": recommendation,
        "recommendation": recommendation_detail,
        "note": "Results compare live registered services on this cluster; experimental distributed modes appear only after a verified runtime is deployed.",
    }
    data = results()
    data.setdefault("runs", []).append(run)
    data["runs"] = data["runs"][-100:]
    atomic_json(BENCHMARKS_FILE, data)
    return run


def _recommend(kind: str, successful: list[dict[str, Any]]):
    if not successful:
        return {"mode": "none", "reason": "No candidate completed the benchmark successfully."}
    if kind != "image":
        fastest = min(successful, key=lambda row: row["median_seconds"])
        return {
            "mode": "lowest-latency-service",
            "instance": fastest["instance"],
            "reason": f"{fastest['instance']} had the lowest measured median latency ({fastest['median_seconds']} s).",
        }
    independent = [row for row in successful if row.get("mode") == "independent-service"]
    distributed = [row for row in successful if row.get("mode") == "distributed-acceleration"]
    if not distributed:
        return {
            "mode": "independent-throughput",
            "instances": [row["instance"] for row in independent],
            "reason": "Use independent image workers for predictable parallel throughput; no verified distributed-image service is registered on this cluster.",
        }
    fastest_distributed = min(distributed, key=lambda row: row["median_seconds"])
    fastest_independent = min(independent, key=lambda row: row["median_seconds"]) if independent else None
    independent_effective = (fastest_independent["median_seconds"] / len(independent)) if fastest_independent and independent else None
    if independent_effective is not None and independent_effective <= fastest_distributed["median_seconds"]:
        return {
            "mode": "independent-throughput",
            "instances": [row["instance"] for row in independent],
            "reason": "Measured per-worker latency and available replicas predict higher aggregate throughput than the verified distributed service.",
        }
    return {
        "mode": "distributed-acceleration",
        "instance": fastest_distributed["instance"],
        "reason": "The verified distributed-image service beat the effective independent-worker result on this cluster.",
    }
