from __future__ import annotations

import requests

HF_API = "https://huggingface.co/api/models"
NVIDIA_PLAYBOOKS = "https://api.github.com/repos/NVIDIA/dgx-spark-playbooks/contents/nvidia"

QUERIES = ["Qwen4", "Muse-Glimmer", "DeepSeek-V4", "GLM-5", "Qwen3.8", "Qwen-Image", "Wan2.2", "NVIDIA-Nemotron", "Qwen3", "FLUX"]


def _estimate_sparks(total_bytes):
    if not total_bytes:
        return None
    gb = total_bytes / (1024 ** 3)
    # Conservative model-file based estimate; runtime activation/KV memory can be larger.
    if gb <= 70:
        return 1
    if gb <= 180:
        return 2
    if gb <= 360:
        return 4
    return 8


_DTYPE_BITS = {"F64": 64, "I64": 64, "F32": 32, "I32": 32, "F16": 16, "BF16": 16, "I16": 16}


def _safetensors_bytes(safe):
    """Weight size in bytes. Hugging Face reports parameter counts, not bytes."""
    params = safe.get("parameters") if isinstance(safe, dict) else None
    if not isinstance(params, dict) or not params:
        return None
    # Everything not listed (F8, I8, U8, packed 4-bit) is stored as bytes.
    return sum(int(n) * _DTYPE_BITS.get(str(dtype).upper(), 8) // 8 for dtype, n in params.items())


def _backend_hint(m):
    pipeline = m.get("pipeline_tag") or ""
    tags = set(m.get("tags") or [])
    if pipeline in {"text-generation", "image-text-to-text"}:
        return ["vLLM", "TensorRT-LLM candidate"]
    if pipeline in {"text-to-image", "image-to-image"}:
        return ["vLLM-Omni", "ComfyUI"]
    if "video" in pipeline or any("video" in str(t).lower() for t in tags):
        return ["vLLM-Omni", "ComfyUI"]
    return ["Unknown; inspect model card"]


def discover_models(limit_each=10):
    found = {}
    for query in QUERIES:
        try:
            r = requests.get(
                HF_API,
                params={"search": query, "sort": "lastModified", "direction": -1, "limit": limit_each, "full": "true"},
                timeout=15,
            )
            r.raise_for_status()
            for m in r.json():
                mid = m.get("id")
                if not mid:
                    continue
                safe = m.get("safetensors") or {}
                total = _safetensors_bytes(safe)
                tags = (m.get("tags") or [])[:40]
                quant = [t for t in tags if any(q in str(t).lower() for q in ("fp4", "fp8", "awq", "gptq", "gguf", "int4", "nvfp4"))]
                found[mid] = {
                    "id": mid,
                    "lastModified": m.get("lastModified"),
                    "downloads": m.get("downloads", 0),
                    "likes": m.get("likes", 0),
                    "pipeline_tag": m.get("pipeline_tag"),
                    "tags": tags,
                    "size_bytes": total,
                    "estimated_sparks": _estimate_sparks(total),
                    "quantization": quant[:6],
                    "backend_hints": _backend_hint(m),
                    "source": "Hugging Face",
                    "classification": "candidate",
                    "validation": "Discovered upstream; not verified on this DGX Spark topology.",
                }
        except Exception:
            continue
    return sorted(found.values(), key=lambda x: x.get("lastModified") or "", reverse=True)


def discover_nvidia_playbooks():
    try:
        r = requests.get(NVIDIA_PLAYBOOKS, timeout=15)
        r.raise_for_status()
        out = []
        for item in r.json():
            if item.get("type") == "dir":
                out.append({"name": item.get("name"), "html_url": item.get("html_url"), "classification": "official"})
        return sorted(out, key=lambda x: x["name"])
    except Exception:
        return []
