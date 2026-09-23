from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable
from urllib.parse import urlparse

import requests

from .config import load_config, load_secrets
from .manifests import Catalog
from .record_utils import record_node
from .registry import Registry
from .comfy_api import is_comfyui_record, health as comfy_health, runtime_options as comfy_runtime_options
from . import workbench_history as history


CHAT_PRESETS = [
    {"id": "general", "name": "General", "system": "You are a helpful assistant."},
    {"id": "writing", "name": "Writing Assistant", "system": "You are a precise writing assistant. Preserve the author's intent and voice while improving clarity, grammar, structure, and flow."},
    {"id": "cp-style", "name": "CP Style Editor", "system": "Edit copy for Canadian Press style. Preserve facts and quotations. Prefer clear Canadian English and concise news-style prose."},
    {"id": "interview", "name": "Interview Cleanup", "system": "Clean interview transcripts for readability while preserving meaning and quoted wording. Remove obvious verbal clutter only when requested."},
    {"id": "code", "name": "Code Assistant", "system": "You are a senior software engineer. Give practical, correct code and explain tradeoffs concisely."},
    {"id": "research", "name": "Research Assistant", "system": "Help organize and analyze research. Clearly distinguish evidence, assumptions, and unknowns."},
]

IMAGE_PRESETS = [
    {"id": "default", "name": "Default", "size": "1024x1024", "steps": 25, "cfg": 1.0, "negative_prompt": ""},
    {"id": "editorial-product", "name": "Editorial Product", "size": "1536x1024", "steps": 32, "cfg": 1.0, "negative_prompt": "watermark, distorted product, unreadable text", "prompt_suffix": "editorial product photography, controlled studio lighting, clean composition, realistic materials"},
    {"id": "article-header", "name": "16:9 Article Header", "size": "1536x864", "steps": 30, "cfg": 1.0, "negative_prompt": "watermark, text overlay, low detail", "prompt_suffix": "wide 16:9 editorial composition, strong subject separation, magazine feature image"},
    {"id": "magazine-cover", "name": "Magazine Cover Art", "size": "1024x1536", "steps": 35, "cfg": 1.0, "negative_prompt": "watermark, typography, logo", "prompt_suffix": "premium magazine cover artwork, strong focal subject, deliberate negative space, no text"},
    {"id": "portrait", "name": "Portrait", "size": "1024x1536", "steps": 30, "cfg": 1.0, "negative_prompt": "distorted face, extra fingers, watermark", "prompt_suffix": "editorial portrait photography, natural skin texture, deliberate lighting"},
    {"id": "square-social", "name": "Social 1:1", "size": "1024x1024", "steps": 28, "cfg": 1.0, "negative_prompt": "watermark, text", "prompt_suffix": "clean social-media-ready composition"},
]

VIDEO_PRESETS = [
    {"id": "default", "name": "Default", "mode": "video_t2v", "width": 832, "height": 480, "num_frames": 33, "fps": 16, "steps": 40},
    {"id": "cinematic", "name": "Cinematic", "mode": "video_t2v", "width": 1280, "height": 720, "num_frames": 49, "fps": 16, "steps": 40, "prompt_suffix": "cinematic motion, coherent camera movement, realistic temporal consistency"},
    {"id": "product", "name": "Product Motion", "mode": "video_i2v", "width": 832, "height": 480, "num_frames": 33, "fps": 16, "steps": 40, "prompt_suffix": "subtle premium product camera move, controlled reflections, stable geometry"},
    {"id": "vertical", "name": "Vertical Social", "mode": "video_t2v", "width": 480, "height": 832, "num_frames": 49, "fps": 16, "steps": 40, "prompt_suffix": "vertical composition, stable subject framing, smooth motion"},
]


def _capabilities(rec: dict[str, Any]) -> set[str]:
    workload = str(rec.get("workload_id") or "").lower()
    caps = {str(x) for x in (rec.get("capabilities") or [])}
    if any(x in workload for x in ("vllm", "trtllm", "llamacpp", "nemotron", "gpt-oss")):
        caps.update({"chat", "llm"})
    if "image" in workload or is_comfyui_record(rec):
        caps.update({"image", "image_generation"})
    if "wan" in workload or "video" in workload:
        caps.add("video")
    if "t2v" in workload:
        caps.add("video_t2v")
    if "i2v" in workload:
        caps.add("video_i2v")
    return caps


def _backend(rec: dict[str, Any]) -> str:
    workload = str(rec.get("workload_id") or "").lower()
    if is_comfyui_record(rec):
        return "comfyui"
    if "trtllm" in workload:
        return "tensorrt-llm"
    if "llamacpp" in workload:
        return "llama.cpp"
    if "omni" in workload:
        return "vllm-omni"
    if "vllm" in workload:
        return "vllm"
    return str(rec.get("runtime") or rec.get("type") or "service")


def _service_health(rec: dict[str, Any]) -> tuple[str, str]:
    endpoint = str(rec.get("endpoint") or "").rstrip("/")
    if not endpoint:
        return "unavailable", "No endpoint is registered"
    if is_comfyui_record(rec):
        ok, detail = comfy_health(endpoint, timeout=2.5)
        return ("ready" if ok else "unavailable"), detail
    base = endpoint[:-3] if endpoint.endswith("/v1") else endpoint
    headers = _gateway_headers()
    for path in ("/health", "/v1/models"):
        try:
            response = requests.get(base + path, headers=headers, timeout=2.5)
            if response.status_code < 400:
                return "ready", f"HTTP {response.status_code} {path}"
        except Exception as exc:
            detail = str(exc)
    return "unavailable", locals().get("detail", "Health check failed")


def service_catalog(cfg: dict[str, Any] | None = None, registry: Registry | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    registry = registry or Registry()
    cat = Catalog()
    services = []
    for instance, rec in (registry.state.get("installations") or {}).items():
        if not isinstance(rec, dict) or not rec.get("endpoint") or rec.get("type") == "playbook":
            continue
        caps = _capabilities(rec)
        if not caps.intersection({"chat", "llm", "image", "image_generation", "video", "video_t2v", "video_i2v"}):
            continue
        manifest = cat.workloads.get(str(rec.get("workload_id") or "")) or {}
        services.append({
            "instance": instance,
            "name": manifest.get("name") or rec.get("name") or rec.get("workload_id") or instance,
            "workload_id": rec.get("workload_id"),
            "node": record_node(rec, cfg) or None,
            "endpoint": rec.get("endpoint"),
            "backend": _backend(rec),
            "models": list(rec.get("models") or manifest.get("models") or []),
            "capabilities": sorted(caps),
            "status": "checking",
            "health_detail": "",
        })

    # Endpoint checks are parallel so a stopped service cannot make the Workbench
    # model selector wait serially for every timeout.
    def check(item):
        rec = (registry.state.get("installations") or {}).get(item["instance"]) or {}
        status, detail = _service_health(rec)
        item["status"] = status
        item["health_detail"] = detail
        return item
    if services:
        with ThreadPoolExecutor(max_workers=min(8, len(services))) as pool:
            services = list(pool.map(check, services))
    services.sort(key=lambda x: (x.get("name") or "", x.get("node") or ""))

    model_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for svc in services:
        kinds = []
        caps = set(svc["capabilities"])
        if caps.intersection({"chat", "llm"}):
            kinds.append("chat")
        if caps.intersection({"image", "image_generation"}):
            kinds.append("image")
        if caps.intersection({"video", "video_t2v", "video_i2v"}):
            kinds.append("video")
        models = svc["models"] or [svc["workload_id"] or svc["instance"]]
        for kind in kinds:
            for model in models:
                key = (kind, str(model))
                row = model_rows.setdefault(key, {"id": str(model), "kind": kind, "instances": [], "ready_instances": []})
                row["instances"].append(svc["instance"])
                if svc.get("status") == "ready":
                    row["ready_instances"].append(svc["instance"])

    gateway = cfg.get("gateway", {})
    gateway_port = int(gateway.get("port") or 8788)
    return {
        "gateway": {
            "enabled": bool(gateway.get("enabled", True)),
            "browser_url": f"http://localhost:{gateway_port}/v1",
            "controller_url": f"http://127.0.0.1:{gateway_port}/v1",
        },
        "services": services,
        "models": list(model_rows.values()),
        "presets": {"chat": CHAT_PRESETS, "image": IMAGE_PRESETS, "video": VIDEO_PRESETS},
        "connection_modes": [
            {"id": "gateway", "name": "Command Center Gateway", "description": "Recommended. The controller routes to a healthy compatible worker."},
            {"id": "direct", "name": "Direct workload endpoint", "description": "Pin work to one registered service for testing or deterministic routing."},
            {"id": "custom", "name": "Custom endpoint", "description": "Use an OpenAI-compatible endpoint you provide. Credentials are not stored."},
        ],
    }



def image_runtime_options(*, instance: str = "", model: str = "", registry: Registry | None = None) -> dict[str, Any]:
    ident, rec = resolve_service("image", instance=instance, model=model, registry=registry)
    if not is_comfyui_record(rec):
        return {
            "instance": ident,
            "node": record_node(rec, load_config()) or None,
            "endpoint": rec.get("endpoint"),
            "backend": _backend(rec),
            "samplers": [],
            "schedulers": [],
            "loras": [],
            "vaes": [],
            "checkpoints": [],
            "image_models": [{"id": str((rec.get("models") or [rec.get("workload_id") or ident])[0]), "name": str((rec.get("models") or [rec.get("workload_id") or ident])[0]), "type": "api", "dashboard": True}],
            "upscale_models": [],
            "features": {
                "text_to_image": True,
                "image_edit": False,
                "classic_img2img": False,
                "inpaint": False,
                "outpaint": False,
                "core_upscale": False,
                "model_upscale": False,
                "sharpen": False,
                "tiled_vae": False,
                "lora": False,
            },
        }
    options = comfy_runtime_options(str(rec["endpoint"]))
    return {
        "instance": ident,
        "node": record_node(rec, load_config()) or None,
        "endpoint": rec.get("endpoint"),
        "backend": "comfyui",
        **options,
    }



def video_runtime_options(*, instance: str = "", model: str = "", registry: Registry | None = None) -> dict[str, Any]:
    ident, rec = resolve_service("video", instance=instance, model=model, registry=registry)
    caps = _capabilities(rec)
    models = [str(x) for x in (rec.get("models") or [])]
    active_model = model if model and model in models else (models[0] if models else str(rec.get("workload_id") or ident))
    mode = "video_i2v" if "video_i2v" in caps and "video_t2v" not in caps else "video_t2v"
    defaults = {
        "width": 832, "height": 480, "num_frames": 33, "fps": 16,
        "num_inference_steps": 40, "guidance_scale": 4.0,
        "guidance_scale_2": 4.0, "boundary_ratio": 0.875, "flow_shift": 5.0,
    }
    if "I2V" in active_model.upper() or ("video_i2v" in caps and "video_t2v" not in caps):
        mode = "video_i2v"
        defaults.update({"guidance_scale": 1.0, "guidance_scale_2": 1.0, "flow_shift": 12.0})
    return {
        "instance": ident,
        "node": record_node(rec, load_config()) or None,
        "endpoint": rec.get("endpoint"),
        "backend": _backend(rec),
        "model": active_model,
        "models": models,
        "modes": [m for m in ("video_t2v", "video_i2v") if m in caps] or [mode],
        "features": {
            "text_to_video": "video_t2v" in caps or "video" in caps,
            "image_to_video": "video_i2v" in caps,
            "negative_prompt": True,
            "frame_interpolation": _backend(rec) == "vllm-omni",
            "advanced_wan": "wan" in str(rec.get("workload_id") or "").lower() or "wan" in active_model.lower(),
        },
        "defaults": defaults,
    }

def validate_custom_endpoint(value: str) -> str:
    raw = str(value or "").strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Custom endpoint must be an http(s) URL without embedded credentials")
    return raw


def resolve_service(capability: str, *, instance: str = "", model: str = "", registry: Registry | None = None) -> tuple[str, dict[str, Any]]:
    registry = registry or Registry()
    candidates = []
    for ident, rec in (registry.state.get("installations") or {}).items():
        if not isinstance(rec, dict) or not rec.get("endpoint"):
            continue
        caps = _capabilities(rec)
        ok = capability in caps
        if capability == "chat":
            ok = bool(caps.intersection({"chat", "llm"}))
        elif capability == "image":
            ok = bool(caps.intersection({"image", "image_generation"}))
        elif capability == "video":
            ok = bool(caps.intersection({"video", "video_t2v", "video_i2v"}))
        if not ok:
            continue
        if instance and ident != instance:
            continue
        if model and model not in (rec.get("models") or []) and str(rec.get("workload_id") or "") != model:
            continue
        candidates.append((ident, rec))
    if not candidates:
        raise ValueError("No registered service matches that model/connection selection")
    return candidates[0]


def _gateway_headers() -> dict[str, str]:
    key = str(load_secrets().get("vllm_api_key") or "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def _openai_chat_url(base: str) -> str:
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def chat_target(data: dict[str, Any]) -> tuple[str, dict[str, str], str, str]:
    connection = str(data.get("connection") or "gateway")
    model = str(data.get("model") or "")
    instance = str(data.get("instance") or "")
    if connection == "gateway":
        cfg = load_config()
        port = int(cfg.get("gateway", {}).get("port") or 8788)
        headers = _gateway_headers()
        if instance:
            headers["X-DGXCC-Instance"] = instance
        return _openai_chat_url(f"http://127.0.0.1:{port}/v1"), headers, instance, "gateway"
    if connection == "direct":
        ident, rec = resolve_service("chat", instance=instance, model=model)
        return _openai_chat_url(str(rec["endpoint"])), _gateway_headers(), ident, "direct"
    if connection == "custom":
        endpoint = validate_custom_endpoint(str(data.get("custom_endpoint") or ""))
        key = str(data.get("custom_api_key") or "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return _openai_chat_url(endpoint), headers, "", "custom"
    raise ValueError("Unsupported connection mode")


def complete_chat(data: dict[str, Any]) -> dict[str, Any]:
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Prompt is required")
    settings = dict(data.get("settings") or {})
    messages = []
    system_prompt = str(data.get("system_prompt") or "").strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": str(data.get("model") or "") or None,
        "messages": messages,
        "temperature": _float_setting(settings, "temperature", 0.7, 0.0, 2.0),
        "top_p": _float_setting(settings, "top_p", 0.9, 0.0, 1.0),
        "max_tokens": _int_setting(settings, "max_tokens", 4096, 1, 65536),
        "stream": False,
    }
    payload = {k: v for k, v in payload.items() if v is not None}
    url, headers, resolved_instance, resolved_connection = chat_target(data)
    started = time.time()
    response = requests.post(url, json=payload, headers=headers, timeout=7200)
    try:
        body = response.json()
    except Exception:
        body = {"detail": response.text}
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code}: {body}")
    choices = body.get("choices") or [] if isinstance(body, dict) else []
    message = (choices[0].get("message") or {}) if choices else {}
    route = body.get("dgxcc") or {} if isinstance(body, dict) else {}
    return {
        "model": str(data.get("model") or body.get("model") or ""),
        "content": str(message.get("content") or ""),
        "reasoning": str(message.get("reasoning_content") or message.get("reasoning") or ""),
        "usage": body.get("usage") if isinstance(body, dict) else None,
        "instance": route.get("instance") or resolved_instance or None,
        "node": route.get("node") or None,
        "connection": resolved_connection,
        "elapsed_s": round(time.time() - started, 3),
    }


def _event(kind: str, **payload) -> bytes:
    return (json.dumps({"type": kind, **payload}, ensure_ascii=False) + "\n").encode("utf-8")


def _float_setting(settings: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    try:
        value = float(settings.get(key, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _int_setting(settings: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(settings.get(key, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def stream_chat(data: dict[str, Any], owner: str) -> Iterable[bytes]:
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        yield _event("error", message="Prompt is required")
        return
    model = str(data.get("model") or "")
    system_prompt = str(data.get("system_prompt") or "").strip()
    settings = dict(data.get("settings") or {})
    conversation_id = str(data.get("conversation_id") or "")
    if conversation_id:
        conv = history.get_conversation(conversation_id)
        if not conv or conv.get("owner") != owner:
            yield _event("error", message="Conversation was not found")
            return
    else:
        title = prompt.replace("\n", " ").strip()[:72] or "New chat"
        conv = history.create_conversation(
            owner,
            title=title,
            model=model,
            connection=str(data.get("connection") or "gateway"),
            instance=str(data.get("instance") or ""),
            endpoint=str(data.get("custom_endpoint") or ""),
            system_prompt=system_prompt,
            settings=settings,
        )
        conversation_id = conv["id"]

    history.update_conversation(
        conversation_id,
        model=model,
        connection=str(data.get("connection") or "gateway"),
        instance=str(data.get("instance") or ""),
        endpoint=str(data.get("custom_endpoint") or ""),
        system_prompt=system_prompt,
        settings=settings,
    )
    history.append_message(conversation_id, "user", prompt)
    conv = history.get_conversation(conversation_id) or {"messages": []}
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for msg in conv.get("messages") or []:
        if msg.get("role") in {"user", "assistant"}:
            messages.append({"role": msg["role"], "content": msg["content"]})

    payload = {
        "model": model or None,
        "messages": messages,
        "temperature": _float_setting(settings, "temperature", 0.7, 0.0, 2.0),
        "top_p": _float_setting(settings, "top_p", 0.9, 0.0, 1.0),
        "max_tokens": _int_setting(settings, "max_tokens", 4096, 1, 65536),
        "stream": True,
    }
    payload = {k: v for k, v in payload.items() if v is not None}
    try:
        url, headers, resolved_instance, resolved_connection = chat_target(data)
        started = time.time()
        yield _event(
            "meta",
            conversation_id=conversation_id,
            model=model,
            connection=resolved_connection,
            instance=resolved_instance,
            endpoint=url.rsplit("/chat/completions", 1)[0],
        )
        with requests.post(url, json=payload, headers=headers, timeout=7200, stream=True) as response:
            if response.status_code >= 400:
                try:
                    detail = response.json()
                except Exception:
                    detail = response.text
                raise RuntimeError(f"HTTP {response.status_code}: {detail}")
            # Gateway routing is selected only after the upstream request opens.
            # Publish a second meta event with the actual instance so the dashboard
            # can show which Spark/service handled a streamed conversation.
            actual_instance = str(response.headers.get("X-DGXCC-Instance") or resolved_instance or "")
            if actual_instance != (resolved_instance or ""):
                yield _event(
                    "meta",
                    conversation_id=conversation_id,
                    model=model,
                    connection=resolved_connection,
                    instance=actual_instance,
                    endpoint=url.rsplit("/chat/completions", 1)[0],
                )
            assistant = []
            reasoning = []
            for raw in response.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                line = raw.strip()
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                if item.get("error"):
                    error = item.get("error")
                    message = error.get("message") if isinstance(error, dict) else str(error)
                    raise RuntimeError(message or "Upstream streaming request failed")
                choices = item.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                message = choices[0].get("message") or {}
                text = delta.get("content") if delta else message.get("content")
                think = (delta.get("reasoning_content") or delta.get("reasoning")) if delta else (message.get("reasoning_content") or message.get("reasoning"))
                if think:
                    reasoning.append(str(think))
                    yield _event("reasoning", text=str(think))
                if text:
                    assistant.append(str(text))
                    yield _event("delta", text=str(text))
            final = "".join(assistant)
            if final:
                history.append_message(
                    conversation_id,
                    "assistant",
                    final,
                    {"model": model, "instance": actual_instance, "connection": resolved_connection, "elapsed_s": round(time.time() - started, 3), "reasoning": "".join(reasoning)},
                )
            yield _event("done", conversation_id=conversation_id, elapsed_s=round(time.time() - started, 3))
    except Exception as exc:
        yield _event("error", conversation_id=conversation_id, message=str(exc))


def proxy_request(data: dict[str, Any]) -> dict[str, Any]:
    connection = str(data.get("connection") or "gateway")
    instance = str(data.get("instance") or "")
    capability = str(data.get("capability") or "chat")
    if connection == "gateway":
        cfg = load_config()
        port = int(cfg.get("gateway", {}).get("port") or 8788)
        base = f"http://127.0.0.1:{port}"
        headers = _gateway_headers()
        if instance:
            headers["X-DGXCC-Instance"] = instance
    elif connection == "direct":
        ident, rec = resolve_service(capability, instance=instance, model=str(data.get("model") or ""))
        base = str(rec["endpoint"]).rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        headers = _gateway_headers()
        instance = ident
    elif connection == "custom":
        base = validate_custom_endpoint(str(data.get("custom_endpoint") or ""))
        headers = {}
        key = str(data.get("custom_api_key") or "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
    else:
        raise ValueError("Unsupported connection mode")

    path = str(data.get("path") or "/health").strip()
    if not path.startswith("/"):
        path = "/" + path
    method = str(data.get("method") or "GET").upper()
    if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
        raise ValueError("Unsupported HTTP method")
    started = time.time()
    response = requests.request(method, base + path, json=data.get("body") if method != "GET" else None, headers=headers, timeout=min(max(int(data.get("timeout_s") or 120), 1), 7200))
    content_type = response.headers.get("content-type", "")
    text = response.text
    if len(text) > 2_000_000:
        text = text[:2_000_000] + "\n… response truncated by Command Center …"
    try:
        body = response.json() if "json" in content_type or text.lstrip().startswith(("{", "[")) else text
    except Exception:
        body = text
    return {
        "status": response.status_code,
        "ok": response.ok,
        "elapsed_ms": round((time.time() - started) * 1000),
        "content_type": content_type,
        "instance": instance or None,
        "url": base + path,
        "body": body,
    }
