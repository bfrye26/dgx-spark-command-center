from __future__ import annotations

from copy import deepcopy
from typing import Any

_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "reliable-llm-task",
        "name": "Reliable LLM task",
        "category": "AI",
        "description": "Run an LLM job with automatic retry and a bounded retry delay.",
        "metadata": {"tags": ["llm", "retry"], "starter": True},
        "definition": {
            "steps": [
                {
                    "id": "generate",
                    "type": "job",
                    "name": "Run LLM task",
                    "with": {"kind": "llm", "prompt": "Summarize the input provided to this workflow.", "params": {}, "timeout_seconds": 21600},
                    "retry": {"max_attempts": 3, "delay_seconds": 15, "backoff": 2.0},
                }
            ]
        },
    },
    {
        "id": "image-to-video",
        "name": "Image to video pipeline",
        "category": "Creative",
        "description": "Generate a keyframe, then pass the completed image file directly into an image-to-video job.",
        "metadata": {"tags": ["image", "video", "creative"], "starter": True},
        "definition": {
            "steps": [
                {
                    "id": "keyframe",
                    "type": "job",
                    "name": "Generate keyframe",
                    "with": {"kind": "image", "prompt": "A cinematic product shot on a clean studio set", "params": {"width": 1024, "height": 1024}},
                    "retry": {"max_attempts": 2, "delay_seconds": 20, "backoff": 2.0},
                },
                {
                    "id": "animate",
                    "type": "job",
                    "name": "Animate keyframe",
                    "with": {"kind": "video_i2v", "prompt": "Slow cinematic camera movement with natural parallax", "params": {"_dgxcc_source_path": "{{steps.keyframe.output_path}}"}},
                    "retry": {"max_attempts": 2, "delay_seconds": 30, "backoff": 2.0},
                },
            ]
        },
    },
    {
        "id": "safe-service-restart",
        "name": "Safe service restart",
        "category": "Operations",
        "description": "Restart a managed workload and allow a short settling period before later workflow steps continue.",
        "metadata": {"tags": ["operations", "service"], "starter": True},
        "definition": {
            "steps": [
                {"id": "restart", "type": "workload_action", "name": "Restart service", "with": {"instance": "REPLACE_WITH_INSTANCE", "action": "restart"}, "retry": {"max_attempts": 2, "delay_seconds": 10}},
                {"id": "settle", "type": "delay", "name": "Wait for service", "with": {"seconds": 20}},
            ]
        },
    },
    {
        "id": "temporary-container",
        "name": "Temporary container task",
        "category": "Containers",
        "description": "Deploy a universal container, keep it available for a defined window, then remove it and release reservations.",
        "metadata": {"tags": ["container", "ephemeral"], "starter": True},
        "definition": {
            "steps": [
                {"id": "deploy", "type": "universal_deploy", "name": "Deploy container", "with": {"spec": {"name": "temporary-task", "image": "REPLACE_WITH_IMAGE", "gpu": False, "resources": {"memory_gb": 4, "gpu_fraction": 0}, "ports": []}}},
                {"id": "window", "type": "delay", "name": "Run window", "with": {"seconds": 60}},
                {"id": "cleanup", "type": "universal_remove", "name": "Remove container", "with": {"instance": "{{steps.deploy.instance}}"}, "continue_on_error": True},
            ]
        },
    },
]


def catalog() -> list[dict[str, Any]]:
    return deepcopy(_TEMPLATES)


def get(template_id: str) -> dict[str, Any] | None:
    return next((deepcopy(x) for x in _TEMPLATES if x["id"] == template_id), None)
