from __future__ import annotations

from typing import Any

from .connections import build_connection_info

OFFICIAL_DOCS = [
    {
        "name": "vLLM OpenAI-compatible server",
        "kind": "chat",
        "url": "https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/",
        "description": "Official vLLM guide for OpenAI-compatible chat, completions, embeddings, and supported client patterns.",
    },
    {
        "name": "vLLM-Omni serving overview",
        "kind": "video",
        "url": "https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/",
        "description": "Official overview of vLLM-Omni HTTP APIs for multimodal workloads.",
    },
    {
        "name": "vLLM-Omni Videos API",
        "kind": "video",
        "url": "https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/videos_api/",
        "description": "Official asynchronous and synchronous video generation API reference.",
    },
    {
        "name": "ComfyUI basic API example",
        "kind": "image",
        "url": "https://github.com/Comfy-Org/ComfyUI/blob/master/script_examples/basic_api_example.py",
        "description": "Official ComfyUI example for submitting an exported workflow to /prompt.",
    },
    {
        "name": "ComfyUI WebSocket API example",
        "kind": "image",
        "url": "https://github.com/Comfy-Org/ComfyUI/blob/master/script_examples/websockets_api_example.py",
        "description": "Official ComfyUI example for progress/completion over WebSocket and image retrieval.",
    },
    {
        "name": "OpenAI Python client",
        "kind": "client",
        "url": "https://github.com/openai/openai-python",
        "description": "The OpenAI Python client can be pointed at an OpenAI-compatible base URL such as the Command Center gateway.",
    },
]


def _first_model(workbench: dict[str, Any], kind: str, default: str) -> str:
    for row in workbench.get("models") or []:
        if isinstance(row, dict) and row.get("kind") == kind and row.get("id"):
            return str(row["id"])
    return default


def build_guides(cfg: dict[str, Any], services: list[dict[str, Any]], workbench: dict[str, Any]) -> dict[str, Any]:
    connections = build_connection_info(cfg, services)
    controller = connections.get("controller") or {}
    base = str((workbench.get("gateway") or {}).get("browser_url") or controller.get("gateway_local_url") or "http://localhost:8788/v1").rstrip("/")
    chat_model = _first_model(workbench, "chat", "YOUR_CHAT_MODEL")
    image_model = _first_model(workbench, "image", "YOUR_IMAGE_MODEL")
    video_model = _first_model(workbench, "video", "YOUR_VIDEO_MODEL")

    tunnel = str(controller.get("tunnel_command") or "")
    curl_models = f'''curl "{base}/models" \\\n  -H "Authorization: Bearer $DGXCC_API_KEY"'''
    curl_chat = f'''curl "{base}/chat/completions" \\\n  -H "Authorization: Bearer $DGXCC_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '{{"model":"{chat_model}","messages":[{{"role":"user","content":"Hello from my desktop"}}]}}' '''.rstrip()
    python_chat = f'''from openai import OpenAI

client = OpenAI(
    base_url="{base}",
    api_key="YOUR_COMMAND_CENTER_API_KEY",
)

response = client.chat.completions.create(
    model="{chat_model}",
    messages=[{{"role": "user", "content": "Hello from my desktop"}}],
)
print(response.choices[0].message.content)'''
    powershell_chat = f'''$headers = @{{ Authorization = "Bearer $env:DGXCC_API_KEY" }}
$body = @{{
  model = "{chat_model}"
  messages = @(@{{ role = "user"; content = "Hello from Windows" }})
}} | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri "{base}/chat/completions" -Method Post -Headers $headers -ContentType "application/json" -Body $body'''
    curl_image = f'''curl "{base}/images/generations" \\\n  -H "Authorization: Bearer $DGXCC_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '{{"model":"{image_model}","prompt":"A studio product photograph","size":"1024x1024","response_format":"b64_json"}}' '''.rstrip()
    curl_video = f'''curl "{base}/videos" \\\n  -H "Authorization: Bearer $DGXCC_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '{{"model":"{video_model}","prompt":"A cinematic tracking shot at sunrise","width":832,"height":480,"num_frames":33,"fps":16}}' '''.rstrip()

    curl_embeddings = f'''curl "{base}/embeddings" \
  -H "Authorization: Bearer $DGXCC_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{{"model":"YOUR_EMBEDDING_MODEL","input":["DGX Spark Command Center"]}}' '''.rstrip()
    curl_rerank = f'''curl "{base}/rerank" \
  -H "Authorization: Bearer $DGXCC_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{{"model":"YOUR_RERANK_MODEL","query":"DGX Spark","documents":["Document one","Document two"]}}' '''.rstrip()

    direct = []
    for svc in connections.get("services") or []:
        if not isinstance(svc, dict):
            continue
        caps = list(svc.get("capabilities") or [])
        direct.append({
            "name": svc.get("name"),
            "instance": svc.get("instance"),
            "node": svc.get("node"),
            "status": svc.get("status"),
            "capabilities": caps,
            "direct_url": svc.get("direct_url"),
            "local_url": svc.get("local_url"),
            "tunnel_command": svc.get("tunnel_command"),
            "native_api": "ComfyUI /prompt + /ws" if "comfy" in str(svc.get("workload_id") or "").lower() else "Runtime native API",
        })

    return {
        "gateway": {
            "base_url": base,
            "tunnel_command": tunnel,
            "auth": "Bearer API key",
            "recommended_for": "Desktop apps, scripts, IDE integrations, and clients that support OpenAI-compatible endpoints.",
            "endpoints": [
                {"method": "GET", "path": "/v1/models", "capability": "Discovery", "description": "List registered models/services visible through the gateway."},
                {"method": "POST", "path": "/v1/chat/completions", "capability": "Chat / LLM", "description": "OpenAI-compatible chat completion endpoint with automatic worker routing."},
                {"method": "POST", "path": "/v1/embeddings", "capability": "Embeddings", "description": "Stable embeddings endpoint routed to a registered universal or managed service."},
                {"method": "POST", "path": "/v1/rerank", "capability": "Reranking", "description": "Stable document reranking endpoint for search and RAG applications."},
                {"method": "POST", "path": "/v1/vision", "capability": "Vision", "description": "JSON vision/multimodal inference route for registered vision services."},
                {"method": "POST", "path": "/v1/audio/transcriptions", "capability": "Speech to text", "description": "Multipart audio transcription routed to a registered STT service."},
                {"method": "POST", "path": "/v1/audio/speech", "capability": "Text to speech", "description": "Speech synthesis route that preserves the runtime audio response."},
                {"method": "POST", "path": "/v1/images/generations", "capability": "Images", "description": "OpenAI-style image generation endpoint adapted to supported image runtimes such as ComfyUI."},
                {"method": "POST", "path": "/v1/videos", "capability": "Video", "description": "Create an asynchronous Command Center video job."},
                {"method": "GET", "path": "/v1/videos/{job_id}", "capability": "Video", "description": "Poll video job status."},
                {"method": "GET", "path": "/v1/videos/{job_id}/content", "capability": "Video", "description": "Download a completed MP4."},
                {"method": "DELETE", "path": "/v1/videos/{job_id}", "capability": "Video", "description": "Cancel/delete the active video job through the gateway."},
            ],
        },
        "direct_services": direct,
        "quickstart": [
            {
                "id": "external-desktop",
                "title": "Connect an external desktop",
                "summary": "Keep the gateway private on the controller, create the SSH tunnel, then configure your software as an OpenAI-compatible provider.",
                "steps": [
                    "Start the controller SSH tunnel from the external computer.",
                    f"Use {base} as the API base URL.",
                    "Use the Command Center gateway API key as the Bearer/API key.",
                    "Choose a model returned by GET /v1/models.",
                    "Use Connections when you need a native service endpoint instead of the unified gateway.",
                ],
                "command": tunnel,
            },
            {
                "id": "openai-client",
                "title": "OpenAI-compatible desktop software",
                "summary": "Many coding/chat tools accept a custom OpenAI-compatible Base URL, API key, and model name.",
                "settings": [
                    ["Provider", "OpenAI-compatible / Custom OpenAI"],
                    ["Base URL", base],
                    ["API key", "Command Center gateway key"],
                    ["Model", chat_model],
                ],
            },
            {
                "id": "comfyui-native",
                "title": "Connect directly to ComfyUI",
                "summary": "For native ComfyUI workflows, use the service-specific tunnel from Connections and call /prompt, /ws, /history, and /view on that local endpoint.",
            },
        ],
        "examples": [
            {"id": "models-curl", "title": "Discover models · curl", "language": "bash", "code": curl_models},
            {"id": "chat-curl", "title": "Chat · curl", "language": "bash", "code": curl_chat},
            {"id": "chat-python", "title": "Chat · Python OpenAI client", "language": "python", "code": python_chat},
            {"id": "chat-powershell", "title": "Chat · Windows PowerShell", "language": "powershell", "code": powershell_chat},
            {"id": "embeddings-curl", "title": "Embeddings · curl", "language": "bash", "code": curl_embeddings},
            {"id": "rerank-curl", "title": "Rerank · curl", "language": "bash", "code": curl_rerank},
            {"id": "image-curl", "title": "Generate an image · curl", "language": "bash", "code": curl_image},
            {"id": "video-curl", "title": "Start a video job · curl", "language": "bash", "code": curl_video},
        ],
        "official_docs": OFFICIAL_DOCS,
        "notes": [
            "The Command Center gateway is the stable client-facing endpoint. It can keep desktop configuration unchanged while workloads move between Sparks.",
            "Direct service endpoints are best for debugging or native runtime features that the gateway does not normalize.",
            "A downloaded model is not an API endpoint. A compatible serving workload must be running and registered first.",
            "Do not expose the controller gateway or raw inference services directly to the public internet. Use a trusted LAN, SSH tunnel, VPN, or properly secured reverse proxy.",
        ],
    }
