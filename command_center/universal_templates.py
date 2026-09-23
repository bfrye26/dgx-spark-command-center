from __future__ import annotations

from copy import deepcopy
from typing import Any

_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "gpu-container",
        "name": "GPU container",
        "category": "Compute",
        "description": "Start from any DGX Spark/ARM64-compatible CUDA or framework image and reserve the GPU through Command Center.",
        "image_hint": "Paste a DGX Spark/ARM64-compatible CUDA, PyTorch, TensorFlow, or NGC image.",
        "spec": {"image": "", "gpu": True, "resources": {"memory_gb": 16, "gpu_fraction": 1.0}, "ports": [], "capabilities": []},
        "guide": ["Choose a container image compatible with DGX Spark.", "Add ports or volumes required by the workload.", "Plan placement before deployment so GPU and memory conflicts are visible."],
    },
    {
        "id": "jupyterlab",
        "name": "JupyterLab",
        "category": "Development",
        "description": "Run a notebook environment on a Spark and expose it through a dedicated LAN/tunnel port.",
        "image_hint": "Choose an ARM64-compatible JupyterLab image that contains the libraries you need.",
        "spec": {"image": "", "gpu": True, "resources": {"memory_gb": 16, "gpu_fraction": 1.0}, "ports": [{"host": 8888, "container": 8888}], "capabilities": ["jupyter"], "endpoint_path": "/"},
        "guide": ["Use a notebook image compatible with the Spark architecture.", "Set authentication/token environment variables required by that image.", "Use Connections or an SSH tunnel rather than exposing the notebook directly to the public internet."],
    },
    {
        "id": "http-api",
        "name": "Generic HTTP API",
        "category": "Services",
        "description": "Publish any containerized HTTP service and register its endpoint in the Command Center service registry.",
        "image_hint": "Paste the image for your HTTP service.",
        "spec": {"image": "", "gpu": False, "resources": {"memory_gb": 4, "gpu_fraction": 0.0}, "ports": [{"host": 8000, "container": 8000}], "capabilities": ["http"], "endpoint_path": "/", "health_path": "/health"},
        "guide": ["Map the service's listening port to an unused Spark host port.", "Set health_path if the service provides a health endpoint.", "Use the registered direct endpoint from Connections for software that does not use the unified gateway."],
    },
    {
        "id": "embeddings",
        "name": "Embeddings API",
        "category": "AI APIs",
        "description": "Register an embeddings service so desktop software can call it through /v1/embeddings on the unified gateway.",
        "image_hint": "Choose an embeddings server image compatible with DGX Spark.",
        "spec": {"image": "", "gpu": True, "resources": {"memory_gb": 12, "gpu_fraction": 1.0}, "ports": [{"host": 8080, "container": 8080}], "capabilities": ["embeddings"], "models": [], "gateway_routes": {"embeddings": "/v1/embeddings"}, "health_path": "/health"},
        "guide": ["Set the upstream route to the service's embeddings endpoint if it differs from /v1/embeddings.", "Optionally register model names so they appear in /v1/models.", "External clients keep using the Command Center gateway even if the service moves to another Spark."],
    },
    {
        "id": "reranker",
        "name": "Reranker API",
        "category": "AI APIs",
        "description": "Host a document reranker and normalize access through /v1/rerank.",
        "image_hint": "Choose a reranking server image compatible with DGX Spark.",
        "spec": {"image": "", "gpu": True, "resources": {"memory_gb": 12, "gpu_fraction": 1.0}, "ports": [{"host": 8081, "container": 8080}], "capabilities": ["rerank"], "models": [], "gateway_routes": {"rerank": "/rerank"}, "health_path": "/health"},
        "guide": ["Confirm the upstream rerank route and adjust gateway_routes when necessary.", "Reserve enough memory for the selected cross-encoder/reranker model.", "Call /v1/rerank on the gateway from search/RAG software."],
    },
    {
        "id": "speech-to-text",
        "name": "Speech to text",
        "category": "Audio",
        "description": "Register an STT service for OpenAI-style multipart transcription through /v1/audio/transcriptions.",
        "image_hint": "Choose a Whisper/STT server image compatible with DGX Spark.",
        "spec": {"image": "", "gpu": True, "resources": {"memory_gb": 12, "gpu_fraction": 1.0}, "ports": [{"host": 8082, "container": 8000}], "capabilities": ["stt"], "models": [], "gateway_routes": {"stt": "/v1/audio/transcriptions"}, "health_path": "/health"},
        "guide": ["Use an upstream server that accepts multipart audio uploads.", "Map stt to the runtime's transcription path if it is not OpenAI-compatible.", "Desktop transcription tools can target the stable Command Center gateway."],
    },
    {
        "id": "text-to-speech",
        "name": "Text to speech",
        "category": "Audio",
        "description": "Register a TTS service and route speech synthesis through /v1/audio/speech.",
        "image_hint": "Choose a TTS server image compatible with DGX Spark.",
        "spec": {"image": "", "gpu": True, "resources": {"memory_gb": 12, "gpu_fraction": 1.0}, "ports": [{"host": 8083, "container": 8000}], "capabilities": ["tts"], "models": [], "gateway_routes": {"tts": "/v1/audio/speech"}, "health_path": "/health"},
        "guide": ["Set the upstream TTS route in gateway_routes.", "The gateway preserves the returned audio content type and bytes.", "Use a Direct connection when a runtime exposes advanced voice controls not normalized by the gateway."],
    },
    {
        "id": "vision-api",
        "name": "Vision API",
        "category": "AI APIs",
        "description": "Register a vision or multimodal inference service and expose a stable /v1/vision route.",
        "image_hint": "Choose a vision/multimodal server image compatible with DGX Spark.",
        "spec": {"image": "", "gpu": True, "resources": {"memory_gb": 20, "gpu_fraction": 1.0}, "ports": [{"host": 8084, "container": 8000}], "capabilities": ["vision"], "models": [], "gateway_routes": {"vision": "/v1/vision"}, "health_path": "/health"},
        "guide": ["Map vision to the runtime's JSON inference endpoint.", "Register model IDs when the service can host more than one model.", "For OpenAI-compatible multimodal chat models, the normal /v1/chat/completions route may be preferable."],
    },
]


def catalog() -> list[dict[str, Any]]:
    return deepcopy(_TEMPLATES)


def get(template_id: str) -> dict[str, Any] | None:
    return next((deepcopy(x) for x in _TEMPLATES if x["id"] == template_id), None)
