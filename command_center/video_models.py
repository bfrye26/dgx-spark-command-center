from __future__ import annotations

from typing import Any

from .config import load_config
from .registry import Registry

SUPPORTED_VIDEO_MODELS = [
    {
        "id": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "name": "Wan 2.2 T2V A14B",
        "mode": "video_t2v",
        "workload_id": "wan22-t2v-omni",
        "runtime": "vLLM-Omni",
        "recommended": True,
        "summary": "Wan 2.2 text-to-video through the asynchronous vLLM-Omni Videos API.",
        "defaults": {
            "width": 832,
            "height": 480,
            "num_frames": 33,
            "fps": 16,
            "num_inference_steps": 40,
            "guidance_scale": 4.0,
            "guidance_scale_2": 4.0,
            "boundary_ratio": 0.875,
            "flow_shift": 5.0,
        },
    },
    {
        "id": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        "name": "Wan 2.2 I2V A14B",
        "mode": "video_i2v",
        "workload_id": "wan22-i2v-omni",
        "runtime": "vLLM-Omni",
        "recommended": True,
        "summary": "Wan 2.2 image-to-video through the asynchronous vLLM-Omni Videos API.",
        "defaults": {
            "width": 832,
            "height": 480,
            "num_frames": 33,
            "fps": 16,
            "num_inference_steps": 40,
            "guidance_scale": 1.0,
            "guidance_scale_2": 1.0,
            "boundary_ratio": 0.875,
            "flow_shift": 12.0,
        },
    },
]


def catalog(cfg: dict[str, Any] | None = None, registry: Registry | None = None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    registry = registry or Registry()
    installations = registry.state.get("installations") or {}
    out = []
    for item in SUPPORTED_VIDEO_MODELS:
        row = dict(item)
        deployed = []
        for instance, rec in installations.items():
            if not isinstance(rec, dict):
                continue
            models = [str(x) for x in (rec.get("models") or [])]
            if rec.get("workload_id") != item["workload_id"] and item["id"] not in models:
                continue
            deployed.append({
                "instance": instance,
                "node": rec.get("node"),
                "endpoint": rec.get("endpoint"),
                "models": models,
            })
        row["deployed"] = deployed
        row["deployed_count"] = len(deployed)
        out.append(row)
    return out
