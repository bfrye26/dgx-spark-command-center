from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import itertools
import threading
from collections import OrderedDict
from typing import Any

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse, Response

from . import __version__
from .config import load_secrets
from .registry import Registry
from .comfy_api import health as comfy_health, is_comfyui_record, generate_qwen21, openai_image_response

app = FastAPI(title="DGX Spark Command Center API Gateway", version=__version__)
_COUNTER = itertools.count()
_LOCK = threading.Lock()
_AFFINITY: "OrderedDict[str, str]" = OrderedDict()   # conversation -> instance
_AFFINITY_MAX = 4096


def _conversation_key(payload: dict[str, Any]) -> str:
    """The same for every turn of one conversation: its model and opening messages."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    opening = []
    for message in messages:
        opening.append(message)
        if isinstance(message, dict) and message.get("role") == "user":
            break
    raw = json.dumps([payload.get("model"), opening], sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _authorize(request: Request):
    expected = str(load_secrets().get("vllm_api_key") or "")
    actual = request.headers.get("authorization", "")
    if not expected:
        raise HTTPException(503, "Command Center API key is not configured")
    if not hmac.compare_digest(actual, f"Bearer {expected}"):
        raise HTTPException(401, "Valid Command Center API key required")


def _services(capability: str):
    rows = []
    for ident, rec in Registry().state.get("installations", {}).items():
        endpoint = rec.get("endpoint")
        if not endpoint:
            continue
        workload = str(rec.get("workload_id") or "")
        capabilities = set(rec.get("capabilities") or [])
        if "vllm" in workload or "trtllm" in workload:
            capabilities.add("chat")
        if "image" in workload:
            capabilities.add("image")
        if "wan" in workload or "video" in workload:
            capabilities.add("video")
        if capability in capabilities or (capability == "image" and "image_generation" in capabilities):
            rows.append((ident, rec))
    return rows


def _choose(capability: str, *, model: str = "", instance: str = "", affinity: str = ""):
    candidates = _services(capability)
    if instance:
        candidates = [(ident, rec) for ident, rec in candidates if ident == instance]
    if model:
        matched = [
            (ident, rec) for ident, rec in candidates
            if model in (rec.get("models") or []) or model == str(rec.get("workload_id") or "")
        ]
        if matched:
            candidates = matched
    healthy = []
    key = load_secrets().get("vllm_api_key", "")
    for ident, rec in candidates:
        endpoint = rec["endpoint"].rstrip("/")
        headers = {} if rec.get("type") == "universal" else ({"Authorization": f"Bearer {key}"} if key else {})
        if capability == "image" and is_comfyui_record(rec):
            ok, _ = comfy_health(endpoint, timeout=3)
            if ok:
                healthy.append((ident, rec))
            continue
        base = endpoint[:-3] if endpoint.endswith("/v1") else endpoint
        health_path = str(rec.get("health_path") or "/health")
        if not health_path.startswith("/"):
            health_path = "/" + health_path
        try:
            response = requests.get(base + health_path, headers=headers, timeout=2)
            if response.status_code < 400:
                healthy.append((ident, rec))
                continue
        except Exception:
            pass
        try:
            response = requests.get(base + "/v1/models", headers=headers, timeout=2)
            if response.status_code < 400:
                healthy.append((ident, rec))
        except Exception:
            pass
    if not healthy:
        raise HTTPException(503, f"No healthy {capability} service is registered")
    with _LOCK:
        # Keep a conversation on the Spark that already holds its prompt cache;
        # a new one, or one whose Spark went away, takes the next in turn.
        kept = next((row for row in healthy if affinity and row[0] == _AFFINITY.get(affinity)), None)
        chosen = kept or healthy[next(_COUNTER) % len(healthy)]
        if affinity:
            _AFFINITY[affinity] = chosen[0]
            _AFFINITY.move_to_end(affinity)
            while len(_AFFINITY) > _AFFINITY_MAX:
                _AFFINITY.popitem(last=False)
        return chosen


def _request_parts(ident: str, rec: dict[str, Any], path: str, payload: dict[str, Any]):
    endpoint = rec["endpoint"].rstrip("/")
    base = endpoint if endpoint.endswith("/v1") else endpoint + "/v1"
    key = load_secrets().get("vllm_api_key", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    model = (rec.get("models") or [None])[0]
    body = dict(payload)
    if model and not body.get("model"):
        body["model"] = model
    return base + path, headers, body


def _generic_request_parts(ident: str, rec: dict[str, Any], capability: str, default_path: str, payload: dict[str, Any]):
    endpoint = str(rec["endpoint"]).rstrip("/")
    base = endpoint[:-3] if endpoint.endswith("/v1") else endpoint
    route = str((rec.get("gateway_routes") or {}).get(capability) or default_path)
    if not route.startswith("/"):
        route = "/" + route
    headers = {}
    if rec.get("type") != "universal":
        key = load_secrets().get("vllm_api_key", "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
    body = dict(payload)
    model = (rec.get("models") or [None])[0]
    if model and not body.get("model"):
        body["model"] = model
    return base + route, headers, body


def _forward_generic_selected(ident: str, rec: dict[str, Any], capability: str, default_path: str, payload: dict[str, Any]):
    url, headers, body = _generic_request_parts(ident, rec, capability, default_path, payload)
    response = requests.post(url, json=body, headers=headers, timeout=7200)
    content_type = response.headers.get("content-type", "application/json")
    if response.status_code >= 400:
        try:
            detail = response.json()
        except Exception:
            detail = response.text
        raise HTTPException(response.status_code, detail)
    if "application/json" in content_type:
        try:
            data = response.json()
        except Exception:
            data = {"detail": response.text}
        if isinstance(data, dict):
            data.setdefault("dgxcc", {"instance": ident, "node": rec.get("node")})
        return JSONResponse(data, status_code=response.status_code, headers={"X-DGXCC-Instance": ident})
    return Response(response.content, status_code=response.status_code, media_type=content_type.split(";", 1)[0], headers={"X-DGXCC-Instance": ident})


def _forward_raw_selected(ident: str, rec: dict[str, Any], capability: str, default_path: str, body: bytes, content_type: str):
    endpoint = str(rec["endpoint"]).rstrip("/")
    base = endpoint[:-3] if endpoint.endswith("/v1") else endpoint
    route = str((rec.get("gateway_routes") or {}).get(capability) or default_path)
    if not route.startswith("/"):
        route = "/" + route
    headers = {"Content-Type": content_type} if content_type else {}
    if rec.get("type") != "universal":
        key = load_secrets().get("vllm_api_key", "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
    response = requests.post(base + route, data=body, headers=headers, timeout=7200)
    response_type = response.headers.get("content-type", "application/json")
    if response.status_code >= 400:
        try:
            detail = response.json()
        except Exception:
            detail = response.text
        raise HTTPException(response.status_code, detail)
    if "application/json" in response_type:
        data = response.json()
        if isinstance(data, dict):
            data.setdefault("dgxcc", {"instance": ident, "node": rec.get("node")})
        return JSONResponse(data, headers={"X-DGXCC-Instance": ident})
    return Response(response.content, media_type=response_type.split(";", 1)[0], headers={"X-DGXCC-Instance": ident})


def _forward_selected(ident: str, rec: dict[str, Any], path: str, payload: dict[str, Any]):
    url, headers, body = _request_parts(ident, rec, path, payload)
    response = requests.post(url, json=body, headers=headers, timeout=7200)
    try:
        data = response.json()
    except Exception:
        data = {"detail": response.text}
    if response.status_code >= 400:
        raise HTTPException(response.status_code, data)
    if isinstance(data, dict):
        data.setdefault("dgxcc", {"instance": ident, "node": rec.get("node")})
    return JSONResponse(data, status_code=response.status_code, headers={"X-DGXCC-Instance": ident})


def _stream_selected(ident: str, rec: dict[str, Any], path: str, payload: dict[str, Any]):
    url, headers, body = _request_parts(ident, rec, path, payload)
    body["stream"] = True

    def iterator():
        with requests.post(url, json=body, headers=headers, timeout=7200, stream=True) as response:
            if response.status_code >= 400:
                text = response.text
                yield f"data: {json.dumps({'error': {'message': text, 'status': response.status_code}})}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
                return
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    yield chunk

    return StreamingResponse(
        iterator(),
        media_type="text/event-stream",
        headers={"X-DGXCC-Instance": ident, "Cache-Control": "no-cache"},
    )


@app.get("/health")
async def health():
    return {"ok": True, "version": __version__}


@app.get("/v1/models")
async def models(request: Request):
    _authorize(request)
    data = []
    for capability in ("chat", "image", "video", "embeddings", "rerank", "stt", "tts", "vision"):
        for ident, rec in _services(capability):
            for model in rec.get("models") or []:
                data.append({"id": model, "object": "model", "owned_by": "dgx-spark", "instance": ident, "capability": capability})
    unique = {f"{item['id']}:{item['instance']}:{item['capability']}": item for item in data}
    return {"object": "list", "data": list(unique.values())}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    _authorize(request)
    payload = await request.json()
    model = str(payload.get("model") or "")
    instance = str(request.headers.get("x-dgxcc-instance") or "")
    ident, rec = await asyncio.to_thread(_choose, "chat", model=model, instance=instance, affinity=_conversation_key(payload))
    if payload.get("stream"):
        return _stream_selected(ident, rec, "/chat/completions", payload)
    return await asyncio.to_thread(_forward_selected, ident, rec, "/chat/completions", payload)


@app.post("/v1/images/generations")
async def images(request: Request):
    _authorize(request)
    payload = await request.json()
    prompt = str(payload.pop("prompt", "")).strip()
    if not prompt:
        raise HTTPException(400, "prompt is required")
    ident, rec = await asyncio.to_thread(_choose, "image", model=str(payload.get("model") or ""), instance=str(request.headers.get("x-dgxcc-instance") or ""))
    if is_comfyui_record(rec):
        # ComfyUI has a different native API, so adapt it into the familiar
        # OpenAI images response instead of pretending it exposes /v1/images.
        payload.pop("model", None)
        response_format = payload.pop("response_format", "b64_json")
        if response_format not in {"b64_json", None, ""}:
            raise HTTPException(400, "ComfyUI-backed image generation currently supports response_format=b64_json")
        try:
            images, _ = await asyncio.to_thread(generate_qwen21, rec["endpoint"], prompt, payload)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            raise HTTPException(502, f"ComfyUI generation failed: {exc}")
        return openai_image_response(images, instance=ident, node=rec.get("node") or "")
    payload["prompt"] = prompt
    return await asyncio.to_thread(_forward_selected, ident, rec, "/images/generations", payload)


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    _authorize(request)
    payload = await request.json()
    ident, rec = await asyncio.to_thread(_choose, "embeddings", model=str(payload.get("model") or ""), instance=str(request.headers.get("x-dgxcc-instance") or ""))
    return await asyncio.to_thread(_forward_generic_selected, ident, rec, "embeddings", "/v1/embeddings", payload)


@app.post("/v1/rerank")
async def rerank(request: Request):
    _authorize(request)
    payload = await request.json()
    ident, rec = await asyncio.to_thread(_choose, "rerank", model=str(payload.get("model") or ""), instance=str(request.headers.get("x-dgxcc-instance") or ""))
    return await asyncio.to_thread(_forward_generic_selected, ident, rec, "rerank", "/rerank", payload)


@app.post("/v1/vision")
async def vision(request: Request):
    _authorize(request)
    payload = await request.json()
    ident, rec = await asyncio.to_thread(_choose, "vision", model=str(payload.get("model") or ""), instance=str(request.headers.get("x-dgxcc-instance") or ""))
    return await asyncio.to_thread(_forward_generic_selected, ident, rec, "vision", "/v1/vision", payload)


@app.post("/v1/audio/speech")
async def speech(request: Request):
    _authorize(request)
    payload = await request.json()
    ident, rec = await asyncio.to_thread(_choose, "tts", model=str(payload.get("model") or ""), instance=str(request.headers.get("x-dgxcc-instance") or ""))
    return await asyncio.to_thread(_forward_generic_selected, ident, rec, "tts", "/v1/audio/speech", payload)


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request):
    _authorize(request)
    ident, rec = await asyncio.to_thread(_choose, "stt", instance=str(request.headers.get("x-dgxcc-instance") or ""))
    body = await request.body()
    return await asyncio.to_thread(_forward_raw_selected, ident, rec, "stt", "/v1/audio/transcriptions", body, str(request.headers.get("content-type") or "application/octet-stream"))


@app.post("/v1/videos")
async def videos(request: Request):
    _authorize(request)
    payload = await request.json()
    from .job_queue import submit
    prompt = str(payload.pop("prompt", "")).strip()
    if not prompt:
        raise HTTPException(400, "prompt is required")
    kind = "video_i2v" if payload.get("image_reference") else "video_t2v"
    job = submit(kind, prompt, payload, auto_prepare=bool(payload.pop("auto_prepare", False)), owner="api-gateway")
    return {"id": job["id"], "object": "video", "status": job["status"]}


@app.get("/v1/videos/{job_id}")
async def video_status(job_id: str, request: Request):
    _authorize(request)
    from .job_queue import get
    job = get(job_id)
    if not job:
        raise HTTPException(404, "Unknown video job")
    return {"id": job["id"], "object": "video", "status": job["status"], "error": job.get("error")}


@app.get("/v1/videos/{job_id}/content")
async def video_content(job_id: str, request: Request):
    _authorize(request)
    from pathlib import Path
    from .job_queue import get
    job = get(job_id)
    path = Path(job.get("output_path", "")) if job else None
    if not path or not path.is_file():
        raise HTTPException(404, "Video output is not available")
    return FileResponse(path, filename=path.name, media_type="video/mp4")


@app.delete("/v1/videos/{job_id}")
async def video_cancel(job_id: str, request: Request):
    _authorize(request)
    from .job_queue import cancel
    try:
        return cancel(job_id)
    except KeyError:
        raise HTTPException(404, "Unknown video job")
