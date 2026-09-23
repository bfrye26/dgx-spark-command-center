from __future__ import annotations

import asyncio
import hmac
import shlex
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Form, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import load_config, load_secrets, save_secrets
from .hf_auth import token_status as hf_token_status, save_token as hf_save_token, remove_token as hf_remove_token, repo_access as hf_repo_access
from .image_families import catalog as image_family_catalog, plan as image_family_plan
from .executor import Node, Executor
from .inventory import collect_cluster
from .manifests import Catalog
from .registry import Registry
from .model_library import library as model_library, placement_advice
from .image_models import scan_assets as image_model_assets, search_huggingface as image_model_search, repo_files as image_model_repo_files, category_info as image_model_categories
from .video_models import catalog as video_model_catalog
from .paths import ROOT
from .health import scan as health_scan
from .job_queue import submit as job_submit, list_jobs, cancel as job_cancel, delete as job_delete, cleanup as job_cleanup, start_scheduler, stop_scheduler
from .profile_deployer import transition_plan, is_automatic
from .workloads import WorkloadManager
from .record_utils import canonical_container_records
from .update_manager import command_center_check, dependency_updates, plan_package
from .discovery import discover_models
from .planner import plan_install, cluster_plan
from .auth import Principal, login as auth_login, logout as auth_logout, session as auth_session, permitted, create_user, list_users, set_enabled
from .operations import submit as operation_submit, get as operation_get, list_operations, cancel as operation_cancel, start_worker as start_operation_worker, stop_worker as stop_operation_worker
from .topology import analyze as analyze_topology
from .benchmarking import results as benchmark_results
from .job_queue import owner_active_count, queue_summary
from .placement import place_workload
from .connections import build_connection_info
from .integration_guides import build_guides
from .util import secret_token
from .workbench import service_catalog as workbench_catalog, stream_chat as workbench_stream_chat, proxy_request as workbench_proxy_request, complete_chat as workbench_complete_chat, image_runtime_options as workbench_image_runtime_options, video_runtime_options as workbench_video_runtime_options
from . import workbench_history
from .image_media import save_upload as image_save_upload, get_media as image_get_media, delete_media as image_delete_media, png_info as image_png_info, MAX_UPLOAD_BYTES as IMAGE_MAX_UPLOAD_BYTES
from .resources import cluster_resources, set_drain, reserve as resource_reserve, release as resource_release
from .universal_workloads import plan as universal_plan, deploy as universal_deploy, remove as universal_remove, list_universal
from .universal_templates import catalog as universal_template_catalog
from .workflow_templates import catalog as workflow_template_catalog, get as workflow_template_get
from . import workflows, events

@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_scheduler()
    start_operation_worker()
    from .reconciler import start as start_reconciler
    start_reconciler()
    events.start()
    workflows.start()
    try:
        yield
    finally:
        stop_scheduler()
        stop_operation_worker()
        from .reconciler import stop as stop_reconciler
        stop_reconciler()
        workflows.stop()
        events.stop()


app = FastAPI(title="DGX Spark Command Center", version=__version__, lifespan=lifespan)
STATIC = ROOT / "command_center" / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def principal(req):
    cfg = load_config()
    if not cfg["web"].get("require_auth", True):
        return Principal("local-admin", "admin", 0)
    current = auth_session(req.cookies.get("dgxcc", ""))
    return current[0] if current else None


def guard(req, role="viewer"):
    cfg = load_config()
    if not cfg["web"].get("require_auth", True):
        return Principal("local-admin", "admin", 0)
    current = auth_session(req.cookies.get("dgxcc", ""))
    if not current:
        raise HTTPException(status_code=401, detail="Authentication required")
    user, csrf = current
    if not permitted(user, role):
        raise HTTPException(status_code=403, detail=f"{role} role required")
    if req.method not in {"GET", "HEAD", "OPTIONS"}:
        supplied = req.headers.get("x-dgxcc-csrf", "")
        if not supplied or not hmac.compare_digest(supplied, csrf):
            raise HTTPException(status_code=403, detail="CSRF validation failed")
    return user


def _nodes(cfg=None):
    cfg = cfg or load_config()
    user = cfg["cluster"].get("ssh_user", "")
    return [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]


@app.get("/", response_class=HTMLResponse)
async def index(req: Request):
    if not principal(req):
        return FileResponse(STATIC / "login.html")
    return FileResponse(STATIC / "index.html")


@app.post("/login")
async def login(req: Request, username: str = Form(""), password: str = Form(""), token: str = Form("")):
    result = auth_login(username=username, password=password, bootstrap_token=token)
    if not result:
        return HTMLResponse("Invalid credentials", status_code=403)
    resp = RedirectResponse("/", status_code=303)
    secure = bool((req and req.url.scheme == "https") or load_config()["web"].get("tls_cert"))
    resp.set_cookie("dgxcc", result["token"], httponly=True, secure=secure, samesite="strict", max_age=43200)
    resp.set_cookie("dgxcc_csrf", result["csrf"], httponly=False, secure=secure, samesite="strict", max_age=43200)
    return resp


@app.post("/logout")
async def logout(req: Request):
    auth_logout(req.cookies.get("dgxcc", ""))
    resp = RedirectResponse("/", status_code=303)
    resp.delete_cookie("dgxcc")
    resp.delete_cookie("dgxcc_csrf")
    return resp


@app.get("/api/me")
async def me(req: Request):
    user = guard(req)
    return {"username": user.username, "role": user.role, "quota": user.quota}


@app.get("/api/status")
async def status(req: Request):
    user = guard(req)
    cfg = load_config()
    nodes = _nodes(cfg)
    reg = Registry()
    return {
        "cluster": {
            "name": cfg["cluster"]["name"],
            "spark_count": len(nodes),
            "topology": cfg["cluster"]["topology"],
            "controller": cfg["cluster"]["controller"],
            "active_profile": reg.state.get("active_profile"),
            "legacy_assets": len(reg.state.get("legacy_assets") or {}),
            "version": __version__,
        },
        "nodes": await asyncio.to_thread(collect_cluster, nodes),
        "monitoring": cfg["monitoring"],
        "gateway": cfg.get("gateway", {}),
        "topology": analyze_topology(cfg),
        "queues": queue_summary(),
        "user": {"username": user.username, "role": user.role, "quota": user.quota},
    }


@app.get("/api/catalog")
async def catalog(req: Request):
    guard(req)
    c = Catalog()
    return {"workloads": list(c.workloads.values()), "profiles": list(c.profiles.values())}


@app.get("/api/state")
async def state(req: Request):
    guard(req)
    return Registry().state


@app.get("/api/legacy")
async def legacy(req: Request):
    guard(req)
    reg = Registry()
    return {"scan": reg.state.get("legacy_scan") or {}, "assets": list((reg.state.get("legacy_assets") or {}).values())}


@app.get("/api/links")
async def links(req: Request):
    guard(req)
    cfg = load_config()
    mon = cfg["monitoring"]
    links = [
        {"name": "Grafana", "url": f"http://127.0.0.1:{mon['grafana_port']}", "tunnel": True},
        {"name": "Prometheus", "url": f"http://127.0.0.1:{mon['prometheus_port']}", "tunnel": True},
    ]
    for n in cfg["cluster"].get("nodes", []):
        links.append({"name": f"{n['name']} DGX Dashboard", "url": "http://127.0.0.1:11000", "node": n["management_ip"], "tunnel": True})
    return links


@app.get("/api/workloads")
async def workloads(req: Request):
    guard(req)
    manager = WorkloadManager(load_config(), Registry())
    return await asyncio.to_thread(manager.installed_status)


@app.get("/api/connections")
async def connections(req: Request):
    guard(req)
    cfg = load_config()
    manager = WorkloadManager(cfg, Registry())
    services = await asyncio.to_thread(manager.installed_status)
    services = [row for row in services if row.get("kind") == "service" and row.get("endpoint")]
    return build_connection_info(cfg, services)

@app.get("/api/guides")
async def guides(req: Request):
    guard(req)
    cfg = load_config()
    reg = Registry()
    manager = WorkloadManager(cfg, reg)
    services = await asyncio.to_thread(manager.installed_status)
    services = [row for row in services if row.get("kind") == "service" and row.get("endpoint")]
    workbench = await asyncio.to_thread(workbench_catalog, cfg, reg)
    return build_guides(cfg, services, workbench)


@app.get("/api/settings/gateway-key")
async def gateway_key_status(req: Request):
    guard(req)
    key = str(load_secrets().get("vllm_api_key") or "")
    return {
        "configured": bool(key),
        "fingerprint": (key[:4] + "…" + key[-4:]) if len(key) >= 10 else ("configured" if key else ""),
        "message": "Gateway API key is configured." if key else "Gateway API key is not configured.",
    }


@app.post("/api/settings/gateway-key/reveal")
async def gateway_key_reveal(req: Request):
    guard(req, "admin")
    key = str(load_secrets().get("vllm_api_key") or "")
    if not key:
        raise HTTPException(404, "Gateway API key is not configured")
    return {"api_key": key}


@app.post("/api/settings/gateway-key/rotate")
async def gateway_key_rotate(req: Request):
    guard(req, "admin")
    sec = load_secrets()
    sec["vllm_api_key"] = secret_token(32)
    save_secrets(sec)
    return {
        "api_key": sec["vllm_api_key"],
        "warning": "Existing external clients using the previous gateway API key must be updated.",
    }


@app.post("/api/workloads/plan")
async def workload_plan(req: Request):
    guard(req)
    data = await req.json()
    manifest = Catalog().workloads.get(data.get("workload"))
    if not manifest:
        raise HTTPException(404, "Unknown workload")
    nodes = _nodes()
    node_name = data.get("node")
    if int(manifest.get("min_sparks", 1)) > 1 or not node_name:
        return await asyncio.to_thread(cluster_plan, manifest, nodes)
    node = next((n for n in nodes if n.name == node_name), None)
    if not node:
        raise HTTPException(404, "Unknown node")
    plan = await asyncio.to_thread(plan_install, manifest, node, cluster_size=len(nodes))
    return plan.to_dict()


@app.post("/api/workloads/install")
async def install_workload(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    wid = data.get("workload")
    node = data.get("node")
    replace = bool(data.get("replace", False))
    manifest = Catalog().workloads.get(wid)
    if not manifest:
        raise HTTPException(404, "Unknown workload")
    verb = "Prepare" if manifest.get("handler") == "playbook" else "Install"
    return operation_submit(
        "workload.install",
        f"{verb} {manifest['name']}",
        {"workload": wid, "node": node, "replace": replace},
        owner=user.username,
    )


@app.post("/api/workloads/{instance}/{action}")
async def workload_control(instance: str, action: str, req: Request):
    user = guard(req, "operator")
    if action not in {"start", "stop", "restart", "remove"}:
        raise HTTPException(400, "Unsupported action")
    return operation_submit(
        "workload.control",
        f"{action.title()} {instance}",
        {"instance": instance, "action": action},
        owner=user.username,
    )


@app.get("/api/workloads/{instance}/logs")
async def workload_logs(instance: str, req: Request, tail: int = 200):
    guard(req)
    rec = Registry().state.get("installations", {}).get(instance)
    if not rec:
        raise HTTPException(404, "Unknown workload instance")
    def collect_logs():
        nodes = {n.name: n for n in _nodes()}
        chunks = []
        for item in canonical_container_records(rec, load_config()):
            node = nodes.get(item.get("node"))
            if not node:
                continue
            p = Executor(node).command(f"docker logs --tail {max(10,min(tail,1000))} {shlex.quote(item['name'])} 2>&1 || true", timeout=30)
            chunks.append(f"===== {node.name} / {item['name']} =====\n{p.stdout}")
        return {"logs": "\n".join(chunks)}
    return await asyncio.to_thread(collect_logs)


@app.get("/api/workbench/catalog")
async def ai_workbench_catalog(req: Request):
    guard(req)
    return await asyncio.to_thread(workbench_catalog)


@app.post("/api/workbench/chat/stream")
async def ai_workbench_chat(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    if str(data.get("connection") or "") == "custom" and user.role != "admin":
        raise HTTPException(403, "Custom Workbench endpoints require admin access")
    return StreamingResponse(
        workbench_stream_chat(data, user.username),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
    )


@app.post("/api/workbench/chat/compare")
async def ai_workbench_chat_compare(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    items = data.get("items") or []
    if not isinstance(items, list) or len(items) != 2:
        raise HTTPException(400, "Compare mode requires exactly two model selections")
    for item in items:
        if str(item.get("connection") or "") == "custom" and user.role != "admin":
            raise HTTPException(403, "Custom Workbench endpoints require admin access")
        item["prompt"] = str(data.get("prompt") or "")
        item["system_prompt"] = str(data.get("system_prompt") or "")
        item["settings"] = dict(data.get("settings") or {})
    try:
        results = await asyncio.gather(*(asyncio.to_thread(workbench_complete_chat, item) for item in items))
        return {"results": results}
    except Exception as exc:
        raise HTTPException(502, str(exc))


@app.get("/api/workbench/conversations")
async def ai_workbench_conversations(req: Request, limit: int = 100):
    user = guard(req)
    owner = None if user.role == "admin" else user.username
    return await asyncio.to_thread(workbench_history.list_conversations, owner, max(1, min(limit, 500)))


@app.get("/api/workbench/conversations/{conversation_id}")
async def ai_workbench_conversation(conversation_id: str, req: Request):
    user = guard(req)
    item = await asyncio.to_thread(workbench_history.get_conversation, conversation_id)
    if not item:
        raise HTTPException(404, "Conversation not found")
    if user.role != "admin" and item.get("owner") != user.username:
        raise HTTPException(403, "This conversation belongs to another user")
    return item


@app.delete("/api/workbench/conversations/{conversation_id}")
async def ai_workbench_delete_conversation(conversation_id: str, req: Request):
    user = guard(req, "operator")
    item = await asyncio.to_thread(workbench_history.get_conversation, conversation_id)
    if not item:
        raise HTTPException(404, "Conversation not found")
    if user.role != "admin" and item.get("owner") != user.username:
        raise HTTPException(403, "This conversation belongs to another user")
    await asyncio.to_thread(workbench_history.delete_conversation, conversation_id)
    return {"ok": True}


@app.get("/api/workbench/image/options")
async def ai_workbench_image_options(req: Request, instance: str = "", model: str = ""):
    guard(req)
    try:
        return await asyncio.to_thread(workbench_image_runtime_options, instance=instance, model=model)
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(502, str(exc))


@app.post("/api/workbench/media")
async def ai_workbench_media_upload(req: Request, file: UploadFile = File(...)):
    user = guard(req, "operator")
    data = await file.read(IMAGE_MAX_UPLOAD_BYTES + 1)
    if len(data) > IMAGE_MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image exceeds the {IMAGE_MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit")
    try:
        item = await asyncio.to_thread(image_save_upload, user.username, file.filename or "image.png", data)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {k: v for k, v in item.items() if k != "path"}


@app.get("/api/workbench/media/{media_id}")
async def ai_workbench_media_get(media_id: str, req: Request):
    user = guard(req)
    item = image_get_media(media_id)
    if not item:
        raise HTTPException(404, "Image upload not found")
    if user.role != "admin" and item.get("owner") != user.username:
        raise HTTPException(403, "You can only access your own Workbench uploads")
    path = Path(item["path"])
    if not path.is_file():
        raise HTTPException(404, "Image upload file is missing")
    return FileResponse(path, media_type=item.get("mime_type") or None, filename=item.get("original_name") or path.name)


@app.get("/api/workbench/media/{media_id}/info")
async def ai_workbench_media_info(media_id: str, req: Request):
    user = guard(req)
    item = image_get_media(media_id)
    if not item:
        raise HTTPException(404, "Image upload not found")
    if user.role != "admin" and item.get("owner") != user.username:
        raise HTTPException(403, "You can only inspect your own Workbench uploads")
    path = Path(item["path"])
    if not path.is_file():
        raise HTTPException(404, "Image upload file is missing")
    try:
        info = await asyncio.to_thread(image_png_info, path.read_bytes())
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"media": {k: v for k, v in item.items() if k != "path"}, "info": info}


@app.delete("/api/workbench/media/{media_id}")
async def ai_workbench_media_delete(media_id: str, req: Request):
    user = guard(req, "operator")
    item = image_get_media(media_id)
    if not item:
        raise HTTPException(404, "Image upload not found")
    if user.role != "admin" and item.get("owner") != user.username:
        raise HTTPException(403, "You can only delete your own Workbench uploads")
    await asyncio.to_thread(image_delete_media, media_id)
    return {"ok": True}


@app.post("/api/workbench/images")
async def ai_workbench_images(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    mode = str(data.get("mode") or "txt2img")
    allowed_modes = {"txt2img", "edit", "img2img", "inpaint", "outpaint", "upscale"}
    if mode not in allowed_modes:
        raise HTTPException(400, "Unsupported image mode")
    prompt = str(data.get("prompt") or "").strip()
    if mode != "upscale" and not prompt:
        raise HTTPException(400, "Prompt is required")
    if mode == "upscale" and not prompt:
        prompt = "Upscale image"
    count = max(1, min(int(data.get("count") or 1), 8))
    if mode == "upscale":
        count = 1
    connection = str(data.get("connection") or "gateway")
    if connection not in {"gateway", "direct"}:
        raise HTTPException(400, "Image Workbench supports Gateway or Direct service connections. Use Playground for custom endpoints.")
    instance = str(data.get("instance") or "") if connection == "direct" else ""
    model = str(data.get("model") or "")
    base = dict(data.get("settings") or {})
    base["_dgxcc_model"] = model
    base["_dgxcc_mode"] = mode
    image_model = str(data.get("image_model") or "")
    if image_model:
        base["_dgxcc_image_model"] = image_model
    if instance:
        base["_dgxcc_instance"] = instance

    def validate_media(media_id: str, label: str) -> str:
        if not media_id:
            return ""
        item = image_get_media(media_id)
        if not item:
            raise HTTPException(400, f"{label} upload was not found")
        if user.role != "admin" and item.get("owner") != user.username:
            raise HTTPException(403, f"{label} does not belong to this user")
        return media_id

    source_upload = validate_media(str(data.get("source_upload") or ""), "Source image")
    mask_upload = validate_media(str(data.get("mask_upload") or ""), "Mask")
    reference_uploads = []
    for media_id in list(data.get("reference_uploads") or [])[:15]:
        reference_uploads.append(validate_media(str(media_id), "Reference image"))
    if mode in {"edit", "img2img", "inpaint", "outpaint", "upscale"} and not source_upload:
        raise HTTPException(400, f"{mode} requires a source image")
    if mode == "inpaint" and not mask_upload:
        raise HTTPException(400, "Inpaint requires a painted or uploaded mask")
    if source_upload:
        base["_dgxcc_source_upload"] = source_upload
    if reference_uploads:
        base["_dgxcc_reference_uploads"] = reference_uploads
    if mask_upload:
        base["_dgxcc_mask_upload"] = mask_upload

    if user.quota and owner_active_count(user.username) + count > user.quota:
        raise HTTPException(429, f"Active job quota would be exceeded ({user.quota})")

    jobs = []
    for _ in range(count):
        params = dict(base)
        params["n"] = max(1, min(int(params.get("batch_size") or 1), 4)) if mode != "upscale" else 1
        if mode != "upscale" and int(params.get("seed", -1) or -1) < 0:
            params["seed"] = -1
        jobs.append(job_submit("image", prompt, params, auto_prepare=bool(data.get("auto_prepare", False)), owner=user.username))
    return {"jobs": jobs, "count": len(jobs), "connection": connection, "instance": instance or None, "mode": mode}


@app.get("/api/workbench/video/runtime")
async def ai_workbench_video_runtime(req: Request, instance: str = "", model: str = ""):
    guard(req)
    try:
        return await asyncio.to_thread(workbench_video_runtime_options, instance=instance, model=model)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@app.post("/api/workbench/video")
async def ai_workbench_video(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(400, "Prompt is required")
    connection = str(data.get("connection") or "gateway")
    if connection not in {"gateway", "direct"}:
        raise HTTPException(400, "Video Workbench supports Gateway or Direct service connections. Use Playground for custom endpoints.")
    mode = str(data.get("mode") or "video_t2v")
    if mode not in {"video_t2v", "video_i2v"}:
        raise HTTPException(400, "Unsupported video mode")
    count = max(1, min(int(data.get("count") or 1), 8))
    params = dict(data.get("settings") or {})
    model = str(data.get("model") or "")
    instance = str(data.get("instance") or "") if connection == "direct" else ""
    params["_dgxcc_model"] = model
    params["_dgxcc_mode"] = mode
    if instance:
        params["_dgxcc_instance"] = instance

    source_upload = str(data.get("source_upload") or "")
    if source_upload:
        item = image_get_media(source_upload)
        if not item:
            raise HTTPException(400, "Reference image upload was not found")
        if user.role != "admin" and item.get("owner") != user.username:
            raise HTTPException(403, "Reference image does not belong to this user")
        params["_dgxcc_source_upload"] = source_upload
    image_reference = str(data.get("image_reference") or "").strip()
    if image_reference:
        params["image_reference"] = {"image_url": image_reference}
    if mode == "video_i2v" and not source_upload and not image_reference:
        raise HTTPException(400, "Image-to-video requires an uploaded source image or reference image URL")

    if user.quota and owner_active_count(user.username) + count > user.quota:
        raise HTTPException(429, f"Active job quota would be exceeded ({user.quota})")

    jobs = [
        job_submit(mode, prompt, dict(params), auto_prepare=bool(data.get("auto_prepare", False)), owner=user.username)
        for _ in range(count)
    ]
    return {"jobs": jobs, "count": len(jobs), "connection": connection, "instance": instance or None, "mode": mode}


@app.post("/api/workbench/request")
async def ai_workbench_request(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    if str(data.get("connection") or "") == "custom" and user.role != "admin":
        raise HTTPException(403, "Custom endpoints require admin access")
    try:
        return await asyncio.to_thread(workbench_proxy_request, data)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(502, str(exc))


@app.get("/api/profiles")
async def profiles(req: Request):
    guard(req)
    def build_profiles():
        cat = Catalog()
        cfg = load_config()
        out = []
        from .profiles import profile_plan
        for profile in cat.profiles.values():
            base = profile_plan(profile, cfg)
            item = {"manifest": profile, "availability": base, "automatic": is_automatic(profile["id"])}
            if base.get("ok") and is_automatic(profile["id"]):
                try:
                    item["transition"] = transition_plan(profile["id"])
                except Exception as exc:
                    item["transition_error"] = str(exc)
            out.append(item)
        return out
    return await asyncio.to_thread(build_profiles)


@app.post("/api/profiles/{profile_id}/apply")
async def profile_apply(profile_id: str, req: Request):
    user = guard(req, "admin")
    data = await req.json()
    return operation_submit(
        "profile.apply",
        f"Apply profile {profile_id}",
        {"profile": profile_id, "creative_choice": data.get("creative_choice")},
        owner=user.username,
    )


@app.get("/api/settings/huggingface")
async def huggingface_settings(req: Request):
    guard(req)
    return await asyncio.to_thread(hf_token_status)


@app.post("/api/settings/huggingface")
async def huggingface_settings_save(req: Request):
    guard(req, "admin")
    data = await req.json()
    try:
        return await asyncio.to_thread(hf_save_token, str(data.get("token") or ""))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/settings/huggingface")
async def huggingface_settings_remove(req: Request):
    guard(req, "admin")
    return await asyncio.to_thread(hf_remove_token)


@app.get("/api/settings/huggingface/access")
async def huggingface_access(req: Request, repo: str = "", filename: str = ""):
    guard(req, "operator")
    return await asyncio.to_thread(hf_repo_access, repo, filename)


@app.get("/api/models/video/catalog")
async def video_models_catalog(req: Request):
    guard(req)
    return await asyncio.to_thread(video_model_catalog)


@app.post("/api/models/video/deploy")
async def video_models_deploy(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    workload = str(data.get("workload_id") or "")
    supported = {row["workload_id"] for row in video_model_catalog()}
    if workload not in supported:
        raise HTTPException(400, "Unsupported one-click video model")
    node = str(data.get("node") or "") or None
    model = next((row for row in video_model_catalog() if row["workload_id"] == workload), None)
    return operation_submit(
        "workload.install",
        f"Install {model['name'] if model else workload}",
        {"workload": workload, "node": node, "replace": bool(data.get("replace", False))},
        owner=user.username,
    )


@app.get("/api/models/image/families")
async def image_model_families(req: Request):
    guard(req)
    return image_family_catalog()


@app.get("/api/models/image/family/plan")
async def image_model_family_plan(req: Request, family: str = "", variant: str = ""):
    guard(req, "operator")
    try:
        return await asyncio.to_thread(image_family_plan, family, variant)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/models/image/family/install")
async def image_model_family_install(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    nodes = data.get("nodes") or ([data.get("node")] if data.get("node") else [])
    nodes = [str(x) for x in nodes if str(x or "").strip()]
    if not nodes:
        raise HTTPException(400, "Choose at least one Spark")
    family = str(data.get("family") or "")
    variant = str(data.get("variant") or "")
    try:
        plan = await asyncio.to_thread(image_family_plan, family, variant)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if not plan.get("access", {}).get("accessible"):
        raise HTTPException(403, plan.get("access", {}).get("reason") or "Hugging Face model access is not authorized")
    operations = []
    for node in dict.fromkeys(nodes):
        operations.append(operation_submit(
            "image-model.family-install",
            f"Install {plan['family']['name']} on {node}",
            {"node": node, "family": family, "variant": variant, "replace": bool(data.get("replace", False))},
            owner=user.username,
        ))
    return {"operations": operations, "count": len(operations), "plan": plan}


@app.get("/api/models/image/assets")
async def image_models_assets(req: Request):
    guard(req)
    return await asyncio.to_thread(image_model_assets)


@app.get("/api/models/image/categories")
async def image_models_categories(req: Request):
    guard(req)
    return image_model_categories()


@app.get("/api/models/image/search")
async def image_models_search(req: Request, q: str = "", limit: int = 20):
    guard(req, "operator")
    try:
        return await asyncio.to_thread(image_model_search, q, limit)
    except Exception as exc:
        raise HTTPException(502, f"Hugging Face search failed: {exc}")


@app.get("/api/models/image/repo")
async def image_models_repo(req: Request, repo: str = ""):
    guard(req, "operator")
    try:
        return await asyncio.to_thread(image_model_repo_files, repo)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Could not inspect Hugging Face repository: {exc}")


@app.post("/api/models/image/install")
async def image_models_install(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    nodes = data.get("nodes") or ([data.get("node")] if data.get("node") else [])
    nodes = [str(x) for x in nodes if str(x or "").strip()]
    if not nodes:
        raise HTTPException(400, "Choose at least one Spark")

    components = data.get("components")
    operations = []
    if isinstance(components, list) and components:
        if len(components) > 32:
            raise HTTPException(400, "A model package can contain at most 32 components")
        package_name = str(data.get("package_name") or data.get("repo") or "Image model package")
        for node in dict.fromkeys(nodes):
            operations.append(operation_submit(
                "image-model.package-install",
                f"Install {package_name} on {node}",
                {"node": node, "package_name": package_name, "components": components},
                owner=user.username,
            ))
        return {"operations": operations, "count": len(operations), "component_count": len(components), "package": True}

    payload_base = {
        "repo": str(data.get("repo") or ""),
        "source_file": str(data.get("source_file") or ""),
        "category": str(data.get("category") or "checkpoint"),
        "destination_name": str(data.get("destination_name") or ""),
    }
    for node in dict.fromkeys(nodes):
        payload = {**payload_base, "node": node}
        operations.append(operation_submit(
            "image-model.install",
            f"Install {payload['source_file']} on {node}",
            payload,
            owner=user.username,
        ))
    return {"operations": operations, "count": len(operations), "package": False}


@app.post("/api/models/image/remove")
async def image_models_remove(req: Request):
    user = guard(req, "admin")
    data = await req.json()
    payload = {
        "node": str(data.get("node") or ""),
        "category": str(data.get("category") or ""),
        "filename": str(data.get("filename") or ""),
    }
    return operation_submit(
        "image-model.remove",
        f"Remove {payload['filename']} from {payload['node']}",
        payload,
        owner=user.username,
    )


@app.get("/api/models")
async def models(req: Request):
    guard(req)
    return await asyncio.to_thread(model_library)


@app.post("/api/models/download")
async def models_download(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    node = data.get("node")
    if not node:
        manifest = {"id": "model-download", "models": [data["model"]]}
        placement = await asyncio.to_thread(place_workload, manifest)
        if not placement.get("selected"):
            raise HTTPException(409, "No reachable Spark is available")
        node = placement["selected"]["node"]
    return operation_submit("model.download", f"Download {data['model']}", {"node": node, "model": data["model"]}, owner=user.username)


@app.post("/api/models/remove")
async def models_remove(req: Request):
    user = guard(req, "admin")
    data = await req.json()
    return operation_submit("model.remove", f"Remove {data['model']}", data, owner=user.username)


@app.post("/api/models/replicate")
async def models_replicate(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    return operation_submit("model.replicate", f"Replicate {data['model']}", data, owner=user.username)


@app.post("/api/models/move")
async def models_move(req: Request):
    user = guard(req, "admin")
    data = await req.json()
    return operation_submit("model.move", f"Move {data['model']}", data, owner=user.username)


@app.post("/api/models/advice")
async def models_advice(req: Request):
    guard(req, "operator")
    data = await req.json()
    return await asyncio.to_thread(placement_advice, data["model"], data.get("target"))


@app.get("/api/resources")
async def resources_api(req: Request):
    guard(req, "viewer")
    return cluster_resources()


@app.post("/api/resources/drain")
async def resources_drain(req: Request):
    guard(req, "admin")
    body = await req.json()
    node = str(body.get("node") or "").strip()
    if not node:
        raise HTTPException(status_code=400, detail="node is required")
    return set_drain(node, bool(body.get("drained", True)), str(body.get("reason") or ""))


@app.post("/api/resources/reservations")
async def resources_reserve(req: Request):
    guard(req, "operator")
    body = await req.json()
    try:
        return resource_reserve(str(body.get("owner") or "manual"), str(body.get("node") or ""), memory_gb=float(body.get("memory_gb") or 0), gpu_fraction=float(body.get("gpu_fraction") or 0), ports=body.get("ports") or [], kind="manual")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/resources/reservations/{owner:path}")
async def resources_release(req: Request, owner: str):
    guard(req, "operator")
    return {"owner": owner, "released": resource_release(owner)}


@app.get("/api/universal-templates")
async def universal_templates_api(req: Request):
    guard(req, "viewer")
    return universal_template_catalog()


@app.get("/api/universal-workloads")
async def universal_list(req: Request):
    guard(req, "viewer")
    return list_universal()


@app.post("/api/universal-workloads/plan")
async def universal_plan_api(req: Request):
    guard(req, "operator")
    try:
        return universal_plan(await req.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/universal-workloads")
async def universal_deploy_api(req: Request):
    guard(req, "operator")
    try:
        return universal_deploy(await req.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/universal-workloads/{instance:path}")
async def universal_remove_api(req: Request, instance: str):
    guard(req, "operator")
    try:
        return universal_remove(instance)
    except KeyError:
        raise HTTPException(status_code=404, detail="Universal workload not found")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/workflow-templates")
async def workflow_templates_api(req: Request):
    guard(req, "viewer")
    return workflow_template_catalog()


@app.post("/api/workflows/from-template/{template_id}")
async def workflow_from_template(req: Request, template_id: str):
    user = guard(req, "operator")
    template = workflow_template_get(template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Workflow template not found")
    body = await req.json()
    try:
        return workflows.create(
            str(body.get("name") or template["name"]),
            body.get("definition") or template["definition"],
            description=str(body.get("description") or template.get("description") or ""),
            owner=user.username,
            metadata=template.get("metadata") or {"starter": True, "category": template.get("category")},
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/workflows")
async def workflows_list(req: Request):
    guard(req, "viewer")
    return workflows.list_workflows()


@app.post("/api/workflows")
async def workflows_create(req: Request):
    user = guard(req, "operator")
    body = await req.json()
    try:
        return workflows.create(str(body.get("name") or ""), body.get("definition") or {"steps": []}, description=str(body.get("description") or ""), owner=user.username)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.put("/api/workflows/{workflow_id}")
async def workflows_update(req: Request, workflow_id: str):
    guard(req, "operator")
    body = await req.json()
    try:
        return workflows.update(workflow_id, str(body.get("name") or ""), body.get("definition") or {"steps": []}, description=str(body.get("description") or ""))
    except KeyError:
        raise HTTPException(status_code=404, detail="Workflow not found")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/workflows/{workflow_id}")
async def workflows_delete(req: Request, workflow_id: str):
    guard(req, "operator")
    try:
        return {"deleted": workflows.delete_workflow(workflow_id)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workflows/{workflow_id}/run")
async def workflows_run(req: Request, workflow_id: str):
    user = guard(req, "operator")
    body = await req.json()
    try:
        return workflows.run(workflow_id, inputs=body.get("inputs") or {}, owner=user.username)
    except KeyError:
        raise HTTPException(status_code=404, detail="Workflow not found")


@app.get("/api/workflow-runs")
async def workflow_runs(req: Request):
    guard(req, "viewer")
    return workflows.list_runs()


@app.get("/api/workflow-runs/{run_id}")
async def workflow_run(req: Request, run_id: str):
    guard(req, "viewer")
    result = workflows.get_run(run_id)
    if not result:
        raise HTTPException(status_code=404, detail="Workflow run not found")
    return result


@app.post("/api/workflow-runs/{run_id}/cancel")
async def workflow_cancel(req: Request, run_id: str):
    guard(req, "operator")
    try:
        return workflows.cancel(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Workflow run not found")


@app.get("/api/workflows/{workflow_id}/schedules")
async def workflow_schedules(req: Request, workflow_id: str):
    guard(req, "viewer")
    return workflows.list_schedules(workflow_id)


@app.post("/api/workflows/{workflow_id}/schedules")
async def workflow_schedule_create(req: Request, workflow_id: str):
    user = guard(req, "operator")
    body = await req.json()
    try:
        return workflows.create_schedule(workflow_id, body.get("spec") or body, owner=user.username, enabled=bool(body.get("enabled", True)))
    except KeyError:
        raise HTTPException(status_code=404, detail="Workflow not found")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workflow-schedules/{schedule_id}/enabled")
async def workflow_schedule_enabled(req: Request, schedule_id: str):
    guard(req, "operator")
    body = await req.json()
    try:
        return workflows.set_schedule_enabled(schedule_id, bool(body.get("enabled", True)))
    except KeyError:
        raise HTTPException(status_code=404, detail="Workflow schedule not found")


@app.delete("/api/workflow-schedules/{schedule_id}")
async def workflow_schedule_delete(req: Request, schedule_id: str):
    guard(req, "operator")
    return {"deleted": workflows.delete_schedule(schedule_id)}


@app.get("/api/workflows/{workflow_id}/hooks")
async def workflow_hooks(req: Request, workflow_id: str):
    guard(req, "viewer")
    return workflows.list_hooks(workflow_id)


@app.post("/api/workflows/{workflow_id}/hooks")
async def workflow_hook_create(req: Request, workflow_id: str):
    user = guard(req, "operator")
    body = await req.json()
    try:
        return workflows.create_hook(workflow_id, name=str(body.get("name") or "Webhook"), owner=user.username, enabled=bool(body.get("enabled", True)))
    except KeyError:
        raise HTTPException(status_code=404, detail="Workflow not found")


@app.delete("/api/workflow-hooks/{hook_id}")
async def workflow_hook_delete(req: Request, hook_id: str):
    guard(req, "operator")
    return {"deleted": workflows.delete_hook(hook_id)}


@app.post("/hooks/{hook_id}")
async def workflow_hook_fire(req: Request, hook_id: str):
    # This is intentionally outside Command Center session/CSRF auth. The hook's
    # high-entropy secret is its credential so CI, scripts, and other systems can
    # trigger a workflow without a browser session.
    secret = str(req.headers.get("x-dgxcc-hook-secret") or "")
    try:
        body = await req.json()
    except Exception:
        body = {}
    inputs = body.get("inputs") if isinstance(body, dict) and isinstance(body.get("inputs"), dict) else (body if isinstance(body, dict) else {})
    try:
        return workflows.fire_hook(hook_id, secret, inputs)
    except PermissionError:
        raise HTTPException(status_code=401, detail="Invalid webhook secret")
    except KeyError:
        raise HTTPException(status_code=404, detail="Webhook not found")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/events")
async def events_list(req: Request, limit: int = 100, unacknowledged_only: bool = False):
    guard(req, "viewer")
    return events.list_events(limit, unacknowledged_only=unacknowledged_only)


@app.post("/api/events/{event_id}/ack")
async def events_ack(req: Request, event_id: str):
    guard(req, "operator")
    body = await req.json()
    try:
        return events.acknowledge(event_id, bool(body.get("acknowledged", True)))
    except KeyError:
        raise HTTPException(status_code=404, detail="Event not found")


@app.get("/api/notification-channels")
async def notification_channels(req: Request):
    guard(req, "viewer")
    return events.list_channels()


@app.post("/api/notification-channels")
async def notification_channel_create(req: Request):
    guard(req, "admin")
    try:
        return events.save_channel(await req.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.put("/api/notification-channels/{channel_id}")
async def notification_channel_update(req: Request, channel_id: str):
    guard(req, "admin")
    try:
        return events.save_channel(await req.json(), channel_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/notification-channels/{channel_id}")
async def notification_channel_delete(req: Request, channel_id: str):
    guard(req, "admin")
    return {"deleted": events.delete_channel(channel_id)}


@app.post("/api/notification-channels/{channel_id}/test")
async def notification_channel_test(req: Request, channel_id: str):
    guard(req, "admin")
    try:
        return await asyncio.to_thread(events.test_channel, channel_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Notification channel not found")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/health")
async def health(req: Request):
    guard(req)
    return await asyncio.to_thread(health_scan)


@app.post("/api/health/repair")
async def health_repair_api(req: Request):
    user = guard(req, "admin")
    data = await req.json()
    return operation_submit("health.repair", f"Repair {data['code']}", data, owner=user.username)


@app.get("/api/jobs")
async def jobs(req: Request):
    user = guard(req)
    rows = list_jobs(100)
    return rows if user.role == "admin" else [row for row in rows if row.get("owner") == user.username]


@app.post("/api/jobs")
async def jobs_submit(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    try:
        if user.quota and owner_active_count(user.username) >= user.quota:
            raise HTTPException(429, f"Active job quota reached ({user.quota})")
        return job_submit(data["kind"], data["prompt"], data.get("params") or {}, auto_prepare=bool(data.get("auto_prepare")), owner=user.username)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/jobs/{job_id}/output")
async def jobs_output(job_id: str, req: Request):
    user = guard(req)
    from .job_queue import get as get_job
    job = get_job(job_id)
    if job and user.role != "admin" and job.get("owner") != user.username:
        raise HTTPException(403, "You can only download your own job outputs")
    if not job or not job.get("output_path"):
        raise HTTPException(404, "Job output is not available")
    path = Path(job["output_path"])
    if not path.is_file():
        raise HTTPException(404, "Output file is missing")
    return FileResponse(path, filename=path.name)


@app.get("/api/jobs/{job_id}/output/{index}")
async def jobs_output_index(job_id: str, index: int, req: Request):
    user = guard(req)
    from .job_queue import get as get_job
    job = get_job(job_id)
    if job and user.role != "admin" and job.get("owner") != user.username:
        raise HTTPException(403, "You can only download your own job outputs")
    if not job or not job.get("output_path"):
        raise HTTPException(404, "Job output is not available")
    if index < 1 or index > 16:
        raise HTTPException(404, "Output index is out of range")
    primary = Path(job["output_path"])
    path = primary if index == 1 else primary.with_name(f"{primary.stem}-{index}{primary.suffix}")
    if not path.is_file():
        raise HTTPException(404, "Requested batch output is missing")
    return FileResponse(path, filename=path.name)


@app.get("/api/jobs/{job_id}/image-info")
async def jobs_image_info(job_id: str, req: Request):
    user = guard(req)
    from .job_queue import get as get_job
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if user.role != "admin" and job.get("owner") != user.username:
        raise HTTPException(403, "You can only inspect your own job outputs")
    if not job.get("output_path"):
        raise HTTPException(404, "Job output is not available")
    path = Path(job["output_path"])
    if not path.is_file():
        raise HTTPException(404, "Output file is missing")
    try:
        return await asyncio.to_thread(image_png_info, path.read_bytes())
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/jobs/{job_id}/cancel")
async def jobs_cancel(job_id: str, req: Request):
    user = guard(req, "operator")
    job = __import__("command_center.job_queue", fromlist=["get"]).get(job_id)
    if job and user.role != "admin" and job.get("owner") != user.username:
        raise HTTPException(403, "You can only cancel your own jobs")
    try:
        return job_cancel(job_id)
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.delete("/api/jobs/{job_id}")
async def jobs_delete(job_id: str, req: Request):
    user = guard(req, "operator")
    from .job_queue import get as get_job
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if user.role != "admin" and job.get("owner") != user.username:
        raise HTTPException(403, "You can only delete your own jobs")
    try:
        return job_delete(job_id, purge_output=True)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except KeyError:
        raise HTTPException(404, "Job not found")


@app.post("/api/jobs/cleanup")
async def jobs_cleanup(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    statuses = data.get("statuses") or ["failed", "cancelled"]
    kind = str(data.get("kind") or "")
    owner = None if user.role == "admin" and bool(data.get("all_users")) else user.username
    try:
        return job_cleanup(statuses=statuses, owner=owner, kind=kind)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/workers/update")
async def workers_update(req: Request):
    user = guard(req, "admin")
    return operation_submit("workers.update", "Update all workers", {}, owner=user.username)


@app.post("/api/workers/repair")
async def workers_repair(req: Request):
    user = guard(req, "admin")
    return operation_submit("workers.repair", "Repair all workers", {}, owner=user.username)


@app.post("/api/backup")
async def backup(req: Request):
    user = guard(req, "admin")
    return operation_submit("backup.create", "Create configuration backup", {}, owner=user.username)


@app.get("/api/updates")
async def updates(req: Request):
    guard(req)
    command_center, dependencies = await asyncio.gather(
        asyncio.to_thread(command_center_check),
        asyncio.to_thread(dependency_updates),
    )
    return {"command_center": command_center, "dependencies": dependencies}


@app.post("/api/updates/plan")
async def updates_plan(req: Request):
    guard(req, "admin")
    data = await req.json()
    source = str(data.get("source") or "").strip()
    if not source:
        raise HTTPException(400, "Package URL or local ZIP path is required")
    try:
        return await asyncio.to_thread(
            plan_package,
            source,
            expected_sha256=data.get("sha256") or None,
            update_workers=bool(data.get("update_workers", True)),
        )
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/updates/apply")
async def updates_apply(req: Request):
    user = guard(req, "admin")
    data = await req.json()
    return operation_submit("update.apply", "Version-aware Command Center cluster upgrade", data, owner=user.username)


@app.post("/api/workers/replace")
async def workers_replace(req: Request):
    user = guard(req, "admin")
    data = await req.json()
    return operation_submit("worker.replace", f"Replace {data['old']}", data, owner=user.username)


@app.get("/api/discovery/models")
async def discovery_models(req: Request):
    guard(req)
    return (await asyncio.to_thread(discover_models))[:50]


@app.get("/api/operations")
async def operations(req: Request, limit: int = 100):
    user = guard(req)
    return list_operations(max(1, min(limit, 500)), owner=None if user.role == "admin" else user.username)


@app.get("/api/operations/{operation_id}")
async def operation(operation_id: str, req: Request):
    user = guard(req)
    item = operation_get(operation_id)
    if not item:
        raise HTTPException(404, "Unknown operation")
    if user.role != "admin" and item.get("owner") != user.username:
        raise HTTPException(403, "This operation belongs to another user")
    return item


@app.post("/api/operations/{operation_id}/cancel")
async def cancel_operation(operation_id: str, req: Request):
    user = guard(req, "operator")
    item = operation_get(operation_id)
    if not item:
        raise HTTPException(404, "Unknown operation")
    if user.role != "admin" and item.get("owner") != user.username:
        raise HTTPException(403, "This operation belongs to another user")
    try:
        return operation_cancel(operation_id)
    except Exception as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/placement")
async def placement(req: Request):
    guard(req, "operator")
    data = await req.json()
    manifest = Catalog().workloads.get(data.get("workload"))
    if not manifest:
        raise HTTPException(404, "Unknown workload")
    return await asyncio.to_thread(place_workload, manifest)


@app.get("/api/topology")
async def topology(req: Request):
    guard(req)
    return analyze_topology(load_config())


@app.get("/api/benchmarks")
async def benchmarks(req: Request):
    guard(req)
    return benchmark_results()


@app.post("/api/benchmarks")
async def benchmark_run(req: Request):
    user = guard(req, "operator")
    data = await req.json()
    return operation_submit("benchmark.run", f"Benchmark {data.get('kind', 'llm')} services", data, owner=user.username)


@app.get("/api/users")
async def users(req: Request):
    guard(req, "admin")
    return list_users()


@app.post("/api/users")
async def users_create(req: Request):
    guard(req, "admin")
    data = await req.json()
    try:
        return create_user(data["username"], data["password"], data.get("role", "operator"), data.get("quota"))
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/users/{username}/enabled")
async def users_enabled(username: str, req: Request):
    guard(req, "admin")
    data = await req.json()
    try:
        set_enabled(username, bool(data.get("enabled")))
        return {"ok": True}
    except KeyError:
        raise HTTPException(404, "Unknown user")
