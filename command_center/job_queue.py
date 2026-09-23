from __future__ import annotations

import base64
import json
import mimetypes
import random
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .config import load_config, load_secrets
from .record_utils import record_node
from .paths import DATA_DIR
from .image_media import read_media, inject_png_text
from .registry import Registry
from .comfy_api import health as comfy_health, is_comfyui_record, generate_advanced, runtime_options as comfy_runtime_options

DB = DATA_DIR / "jobs.db"
OUTPUT = DATA_DIR / "jobs"
_LOCK = threading.Lock()
_SCHEDULER: threading.Thread | None = None
_STOP = threading.Event()

COMPATIBLE = {
    "llm": {"llm", "chat", "coding", "large_llm", "reasoning", "tools"},
    "image": {"image", "image_generation", "image_editing"},
    "video_t2v": {"video_t2v"},
    "video_i2v": {"video_i2v"},
}

LEGACY_CAPABILITIES = {
    "qwen-image21-omni": {"image"},
    "wan22-t2v-omni": {"video_t2v"},
    "wan22-i2v-omni": {"video_i2v"},
    "qwen3-coder-next": {"llm"},
    "qwen35-122b-tp2": {"llm"},
    "nemotron3-super-tp4": {"llm"},
}


def _conn():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=30, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute(
        """CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        prompt TEXT NOT NULL,
        params TEXT NOT NULL,
        status TEXT NOT NULL,
        node TEXT,
        workload TEXT,
        remote_id TEXT,
        output_path TEXT,
        error TEXT,
        auto_prepare INTEGER NOT NULL DEFAULT 0,
        owner TEXT NOT NULL DEFAULT 'admin',
        placement TEXT,
        attempt INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
        )"""
    )
    columns = {row[1] for row in c.execute("PRAGMA table_info(jobs)").fetchall()}
    if "owner" not in columns:
        c.execute("ALTER TABLE jobs ADD COLUMN owner TEXT NOT NULL DEFAULT 'admin'")
    if "placement" not in columns:
        c.execute("ALTER TABLE jobs ADD COLUMN placement TEXT")
    if "attempt" not in columns:
        c.execute("ALTER TABLE jobs ADD COLUMN attempt INTEGER NOT NULL DEFAULT 0")
    c.commit()
    return c


def submit(kind: str, prompt: str, params: dict[str, Any] | None = None, *, auto_prepare=False, owner="admin"):
    if kind not in COMPATIBLE:
        raise ValueError(f"Unsupported job kind: {kind}")
    job_id = "job-" + uuid.uuid4().hex[:16]
    now = datetime.now(timezone.utc).isoformat()
    with closing(_conn()) as c:
        c.execute(
            """INSERT INTO jobs
            (id,kind,prompt,params,status,node,workload,remote_id,output_path,error,auto_prepare,owner,placement,created_at,updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (job_id, kind, prompt, json.dumps(params or {}), "queued", None, None, None, None, None, int(auto_prepare), owner, None, now, now),
        )
        c.commit()
    return get(job_id)


def get(job_id: str):
    with closing(_conn()) as c:
        row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    return _row(row) if row else None


def list_jobs(limit=100):
    with closing(_conn()) as c:
        rows = c.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [_row(r) for r in rows]


def _row(row):
    d = dict(row)
    try:
        d["params"] = json.loads(d["params"])
    except Exception:
        d["params"] = {}
    d["auto_prepare"] = bool(d["auto_prepare"])
    if d.get("placement"):
        try:
            d["placement"] = json.loads(d["placement"])
        except Exception:
            pass
    if d.get("kind") == "image" and d.get("output_path"):
        primary = Path(d["output_path"])
        count = 1 if primary.is_file() else 0
        index = 2
        while index <= 16 and primary.with_name(f"{primary.stem}-{index}{primary.suffix}").is_file():
            count += 1
            index += 1
        d["output_count"] = count
    return d


def _update(job_id, **fields):
    previous_status = None
    if "status" in fields:
        try:
            with closing(_conn()) as c:
                row = c.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
                previous_status = row[0] if row else None
        except Exception:
            previous_status = None
    fields["updated_at"] = datetime.now(timezone.utc).isoformat()
    keys = list(fields)
    values = [fields[k] for k in keys]
    sql = "UPDATE jobs SET " + ",".join(f"{k}=?" for k in keys) + " WHERE id=?"
    with closing(_conn()) as c:
        c.execute(sql, values + [job_id])
        c.commit()
    new_status = fields.get("status")
    if new_status in {"completed", "failed", "cancelled"} and new_status != previous_status:
        try:
            from .events import emit as emit_event
            item = get(job_id) or {}
            severity = "info" if new_status == "completed" else ("warning" if new_status == "cancelled" else "error")
            emit_event(
                f"job.{new_status}",
                f"AI job {new_status}",
                str(item.get("error") or f"{item.get('kind') or 'AI'} job {job_id} {new_status}."),
                severity=severity,
                details={"job_id": job_id, "kind": item.get("kind"), "node": item.get("node"), "workload": item.get("workload"), "owner": item.get("owner")},
                source="jobs",
            )
        except Exception:
            pass


def cancel(job_id):
    job = get(job_id)
    if not job:
        raise KeyError(job_id)
    if job["kind"].startswith("video") and job.get("remote_id") and job.get("workload"):
        endpoint = _endpoint_for_instance(job["workload"])
        if endpoint:
            try:
                requests.delete(f"{endpoint.rstrip('/')}/v1/videos/{job['remote_id']}", headers=_headers(), timeout=10)
            except Exception:
                pass
    _update(job_id, status="cancelled")
    return get(job_id)



def _owned_output_paths(job: dict[str, Any]) -> list[Path]:
    """Return output files owned by a job, constrained to the Command Center job directory."""
    raw = str(job.get("output_path") or "").strip()
    if not raw:
        return []
    try:
        root = OUTPUT.resolve()
        primary = Path(raw).resolve()
        primary.relative_to(root)
    except Exception:
        return []
    paths = [primary]
    if job.get("kind") == "image":
        for index in range(2, 17):
            candidate = primary.with_name(f"{primary.stem}-{index}{primary.suffix}")
            try:
                candidate.resolve().relative_to(root)
            except Exception:
                continue
            if candidate.is_file():
                paths.append(candidate)
    return paths


def delete(job_id: str, *, purge_output: bool = True):
    """Delete a completed/failed/cancelled job and, by default, its local output files."""
    job = get(job_id)
    if not job:
        raise KeyError(job_id)
    if job.get("status") in {"queued", "preparing", "running"}:
        raise RuntimeError("Active jobs cannot be deleted. Cancel the job first.")
    removed_files = []
    if purge_output:
        for path in _owned_output_paths(job):
            try:
                if path.is_file():
                    path.unlink()
                    removed_files.append(str(path))
            except FileNotFoundError:
                pass
    with closing(_conn()) as c:
        c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        c.commit()
    return {"id": job_id, "deleted": True, "removed_files": removed_files}


def cleanup(*, statuses: list[str] | tuple[str, ...] = ("failed", "cancelled"), owner: str | None = None, kind: str = ""):
    allowed = {"completed", "failed", "cancelled"}
    wanted = [str(x) for x in statuses if str(x) in allowed]
    if not wanted:
        raise ValueError("Choose at least one deletable job status")
    jobs = list_jobs(10000)
    selected = [j for j in jobs if j.get("status") in wanted]
    if owner is not None:
        selected = [j for j in selected if j.get("owner") == owner]
    if kind:
        selected = [j for j in selected if (j.get("kind") == kind or (kind == "video" and str(j.get("kind") or "").startswith("video")))]
    results = []
    for job in selected:
        try:
            results.append(delete(job["id"]))
        except Exception as exc:
            results.append({"id": job["id"], "deleted": False, "error": str(exc)})
    return {"count": sum(1 for r in results if r.get("deleted")), "results": results}

def _headers():
    key = load_secrets().get("vllm_api_key", "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def _instances_for(kind):
    reg = Registry().state
    required = COMPATIBLE[kind]
    out = []
    for key, rec in reg.get("installations", {}).items():
        capabilities = set(rec.get("capabilities") or [])
        capabilities.update(LEGACY_CAPABILITIES.get(rec.get("workload_id"), set()))
        if not capabilities.intersection(required):
            continue
        endpoint = rec.get("endpoint")
        if not endpoint:
            continue
        out.append((key, rec))
    return out


def _endpoint_for_instance(instance_key):
    rec = Registry().state.get("installations", {}).get(instance_key)
    return rec.get("endpoint") if rec else None


def _endpoint_bases(endpoint: str):
    endpoint = endpoint.rstrip("/")
    root = endpoint[:-3] if endpoint.endswith("/v1") else endpoint
    return root, root + "/v1"


def _busy_nodes():
    with closing(_conn()) as c:
        rows = c.execute("SELECT DISTINCT node FROM jobs WHERE status IN ('preparing','running') AND node IS NOT NULL").fetchall()
    return {r[0] for r in rows}


def _choose_instance(kind, preferred_instance: str = "", preferred_model: str = "", required_image_model: str = ""):
    busy = _busy_nodes()
    from .config import load_config
    from .executor import Node
    from .inventory import collect_cluster
    from .model_library import library as model_library
    from .placement import score_nodes

    cfg = load_config()
    user = cfg["cluster"].get("ssh_user", "")
    nodes = [Node.from_dict(item, user) for item in cfg["cluster"].get("nodes", [])]
    snapshots = collect_cluster(nodes)
    try:
        models = model_library(cfg)
    except Exception:
        models = []
    instances = _instances_for(kind)
    if preferred_instance:
        instances = [(key, rec) for key, rec in instances if key == preferred_instance]
    if preferred_model:
        instances = [
            (key, rec) for key, rec in instances
            if preferred_model in (rec.get("models") or []) or str(rec.get("workload_id") or "") == preferred_model
        ]
    wanted = sorted({model for _, rec in instances for model in (rec.get("models") or [])})
    node_scores = {
        row["node"]: row
        for row in score_nodes({"id": f"job-{kind}", "models": wanted}, snapshots, models, busy)
    }
    candidates = []
    for key, rec in instances:
        node = record_node(rec, cfg)
        base = dict(node_scores.get(node) or {"node": node, "score": 0, "reasons": [], "penalties": []})
        base["instance"] = key
        base["busy"] = node in busy
        base["healthy"] = False
        # Fast health check. ComfyUI does not expose OpenAI /health or
        # /v1/models, so verify its native object registry instead.
        endpoint = rec.get("endpoint", "").rstrip("/")
        root, v1 = _endpoint_bases(endpoint)
        if kind == "image" and is_comfyui_record(rec):
            base["healthy"], detail = comfy_health(endpoint, timeout=3)
            if not base["healthy"]:
                base.setdefault("penalties", []).append(f"ComfyUI: {detail}")
            elif required_image_model and required_image_model not in {"qwen-image-2.1", "qwen21"}:
                try:
                    options = comfy_runtime_options(endpoint, timeout=3, force=True)
                    available = {str(item.get("id") or "") for item in (options.get("image_models") or []) if isinstance(item, dict)}
                    if required_image_model not in available:
                        base["healthy"] = False
                        base.setdefault("penalties", []).append(f"image model {required_image_model} is not installed on this worker")
                except Exception as exc:
                    base["healthy"] = False
                    base.setdefault("penalties", []).append(f"could not verify image model: {exc}")
        else:
            try:
                r = requests.get(root + "/health", headers=_headers(), timeout=3)
                if r.status_code < 400:
                    base["healthy"] = True
            except Exception:
                try:
                    r = requests.get(v1 + "/models", headers=_headers(), timeout=3)
                    if r.status_code < 400:
                        base["healthy"] = True
                except Exception:
                    pass
        if base["healthy"]:
            base["score"] = float(base.get("score") or 0) + 30
            base.setdefault("reasons", []).append("service health check passed")
        else:
            base["score"] = float(base.get("score") or 0) - 100
            base.setdefault("penalties", []).append("service health check failed")
        candidates.append((key, rec, base))
    candidates.sort(key=lambda item: (-float(item[2].get("score") or 0), item[0]))
    selected = next((item for item in candidates if item[2]["healthy"] and not item[2]["busy"]), None)
    decision = {
        "selected": selected[2] if selected else None,
        "candidates": [item[2] for item in candidates],
        "reason": (
            f"Pinned to requested service {preferred_instance}." if selected and preferred_instance
            else f"Selected a service hosting requested model {preferred_model}." if selected and preferred_model
            else "Selected the highest-scoring healthy, idle service with cache and memory preference." if selected
            else "No healthy idle compatible service is available."
        ),
    }
    return (selected[0], selected[1], decision) if selected else (None, None, decision)


def _auto_prepare(kind):
    # Conservative placement: use a paired Spark with no known running GPU workload.
    from .config import load_config
    from .executor import Node
    from .native_workloads import known_gpu_workloads
    from .manifests import Catalog
    from .workloads import WorkloadManager

    cfg = load_config()
    user = cfg["cluster"].get("ssh_user", "")
    nodes = [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]
    manifest_id = {
        "llm": "qwen3-8b-fast-vllm",
        "image": "qwen-image21-comfyui",
        "video_t2v": "wan22-t2v-omni",
        "video_i2v": "wan22-i2v-omni",
    }[kind]
    manifest = Catalog().workloads[manifest_id]
    for node in nodes:
        try:
            if not known_gpu_workloads(node):
                WorkloadManager(cfg, Registry()).install(manifest, node.name, replace=False)
                return
        except Exception:
            continue


def _clean_workbench_params(params):
    return {k: v for k, v in dict(params or {}).items() if not str(k).startswith("_dgxcc_")}


def _media_tuple(media_id: str):
    if not media_id:
        return None
    item, data = read_media(media_id)
    return item.get("original_name") or item.get("stored_name") or f"{media_id}.png", data


def _annotate_image_output(image: bytes, job: dict, instance_key: str, rec: dict, params: dict, mode: str) -> bytes:
    metadata = {
        "app": "DGX Spark Command Center",
        "version": __import__("command_center", fromlist=["__version__"]).__version__,
        "job_id": job.get("id"),
        "mode": mode,
        "prompt": job.get("prompt"),
        "negative_prompt": params.get("negative_prompt", ""),
        "settings": {k: v for k, v in params.items() if not str(k).startswith("_dgxcc_")},
        "instance": instance_key,
        "node": record_node(rec, load_config()),
        "model": str((job.get("params") or {}).get("_dgxcc_image_model") or (job.get("params") or {}).get("_dgxcc_model") or (rec.get("models") or [""])[0]),
        "backend": "comfyui" if is_comfyui_record(rec) else "openai-image",
    }
    return inject_png_text(image, {"dgxcc": metadata, "parameters": metadata})


def _run_image(job, instance_key, rec):
    raw_params = dict(job.get("params") or {})
    params = _clean_workbench_params(raw_params)
    mode = str(raw_params.get("_dgxcc_mode") or "txt2img")

    # Resolve a random seed before dispatch so the chosen value is persisted,
    # visible in the gallery/PNG Info, and reusable for later edits.
    if mode != "upscale" and int(params.get("seed", -1) or -1) < 0:
        params["seed"] = random.SystemRandom().randrange(0, 2**63 - 1)
        raw_params["seed"] = params["seed"]
        _update(job["id"], params=json.dumps(raw_params))
        job["params"] = raw_params

    if is_comfyui_record(rec):
        def cancelled():
            current = get(job["id"])
            return bool(current and current.get("status") == "cancelled")

        source = _media_tuple(str(raw_params.get("_dgxcc_source_upload") or ""))
        references = []
        for media_id in (raw_params.get("_dgxcc_reference_uploads") or []):
            item = _media_tuple(str(media_id))
            if item:
                references.append(item)
        mask = _media_tuple(str(raw_params.get("_dgxcc_mask_upload") or ""))

        params["image_model"] = str(raw_params.get("_dgxcc_image_model") or "qwen-image-2.1")
        images, prompt_id = generate_advanced(
            rec["endpoint"], mode, job["prompt"], params,
            source=source, references=references, mask=mask, cancel_check=cancelled,
        )
        if not images:
            raise RuntimeError("ComfyUI completed without returning an image")
        primary = OUTPUT / f"{job['id']}.png"
        primary.write_bytes(_annotate_image_output(images[0], job, instance_key, rec, params, mode))
        for index, image in enumerate(images[1:], 2):
            (OUTPUT / f"{job['id']}-{index}.png").write_bytes(
                _annotate_image_output(image, job, instance_key, rec, params, mode)
            )
        return str(primary), prompt_id

    if mode != "txt2img":
        raise RuntimeError(
            f"Image mode '{mode}' requires a ComfyUI editor backend. "
            "Choose a Qwen-Image ComfyUI service or use text-to-image."
        )
    _, endpoint = _endpoint_bases(rec["endpoint"])
    requested_model = str(raw_params.get("_dgxcc_model") or "")
    payload = {
        "model": requested_model or (rec.get("models") or ["Qwen/Qwen-Image-2.1"])[0],
        "prompt": job["prompt"],
        "size": params.pop("size", "1024x1024"),
        "response_format": "b64_json",
        **params,
    }
    r = requests.post(endpoint + "/images/generations", json=payload, headers=_headers(), timeout=7200)
    r.raise_for_status()
    data = base64.b64decode(r.json()["data"][0]["b64_json"])
    path = OUTPUT / f"{job['id']}.png"
    path.write_bytes(_annotate_image_output(data, job, instance_key, rec, params, mode))
    return str(path), None


def _run_llm(job, instance_key, rec):
    _, endpoint = _endpoint_bases(rec["endpoint"])
    params = _clean_workbench_params(job["params"])
    system = params.pop("system", None)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": job["prompt"]})
    requested_model = str((job.get("params") or {}).get("_dgxcc_model") or "")
    payload = {
        "model": params.pop("model", requested_model or (rec.get("models") or [rec.get("workload_id")])[0]),
        "messages": messages,
        "stream": False,
        **params,
    }
    r = requests.post(endpoint + "/chat/completions", json=payload, headers=_headers(), timeout=7200)
    r.raise_for_status()
    response = r.json()
    path = OUTPUT / f"{job['id']}.json"
    path.write_text(json.dumps(response, indent=2), encoding="utf-8")
    return str(path), None


def _run_video(job, instance_key, rec):
    endpoint = rec["endpoint"].rstrip("/")
    raw_params = dict(job.get("params") or {})
    params = _clean_workbench_params(raw_params)
    poll_timeout = int(params.pop("poll_timeout_s", 21600))
    poll_interval = float(params.pop("poll_interval_s", 3))

    # Resolve the random seed before dispatch so it can be reused from history.
    if int(params.get("seed", -1) or -1) < 0:
        params["seed"] = random.SystemRandom().randrange(0, 2**63 - 1)
        raw_params["seed"] = params["seed"]
        _update(job["id"], params=json.dumps(raw_params))
        job["params"] = raw_params

    requested_model = str(raw_params.get("_dgxcc_model") or "")
    if requested_model:
        params["model"] = requested_model

    # multipart/form-data is the native vLLM-Omni Videos API. Preserve native
    # booleans/JSON as useful wire strings rather than Python reprs.
    fields = {"prompt": job["prompt"]}
    for key, value in params.items():
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            fields[key] = "true" if value else "false"
        elif isinstance(value, (dict, list)):
            fields[key] = json.dumps(value, separators=(",", ":"))
        else:
            fields[key] = str(value)

    files = {key: (None, value) for key, value in fields.items()}
    source_id = str(raw_params.get("_dgxcc_source_upload") or "")
    source_path = str(raw_params.get("_dgxcc_source_path") or "").strip()
    if source_id:
        item, data = read_media(source_id)
        files["input_reference"] = (
            item.get("original_name") or item.get("stored_name") or "reference.png",
            data,
            item.get("mime_type") or "image/png",
        )
    elif source_path:
        candidate = Path(source_path).expanduser().resolve()
        try:
            candidate.relative_to(OUTPUT.resolve())
        except Exception as exc:
            raise RuntimeError("Workflow video source path must be a Command Center job output") from exc
        if not candidate.is_file():
            raise RuntimeError("Workflow video source image is missing")
        mime = mimetypes.guess_type(candidate.name)[0] or "image/png"
        if not mime.startswith("image/"):
            raise RuntimeError("Workflow video source must be an image output")
        files["input_reference"] = (candidate.name, candidate.read_bytes(), mime)

    r = requests.post(endpoint + "/v1/videos", files=files, headers=_headers(), timeout=120)
    r.raise_for_status()
    response = r.json()
    remote_id = response.get("id")
    if not remote_id:
        raise RuntimeError("Video backend did not return a job id")
    _update(job["id"], remote_id=remote_id)
    deadline = time.time() + poll_timeout
    while time.time() < deadline:
        current = get(job["id"])
        if current and current["status"] == "cancelled":
            try:
                requests.delete(endpoint + f"/v1/videos/{remote_id}", headers=_headers(), timeout=20)
            except Exception:
                pass
            return None, remote_id
        q = requests.get(endpoint + f"/v1/videos/{remote_id}", headers=_headers(), timeout=20)
        q.raise_for_status()
        info = q.json()
        status = str(info.get("status") or "").lower()
        if status == "completed":
            content = requests.get(endpoint + f"/v1/videos/{remote_id}/content", headers=_headers(), timeout=600)
            content.raise_for_status()
            path = OUTPUT / f"{job['id']}.mp4"
            path.write_bytes(content.content)
            return str(path), remote_id
        if status in {"failed", "cancelled"}:
            error = info.get("error")
            if isinstance(error, dict):
                error = error.get("message") or json.dumps(error)
            raise RuntimeError(error or f"Remote video job {status}")
        time.sleep(poll_interval)
    raise TimeoutError("Video job polling timed out")


def _execute_dispatched(job, instance_key, rec):
    try:
        if job["kind"] == "llm":
            output, remote = _run_llm(job, instance_key, rec)
        elif job["kind"] == "image":
            output, remote = _run_image(job, instance_key, rec)
        else:
            output, remote = _run_video(job, instance_key, rec)
        current = get(job["id"])
        if current and current["status"] == "running" and current.get("attempt") == job.get("attempt"):
            _update(job["id"], status="completed", output_path=output, remote_id=remote, error=None)
    except Exception as exc:
        current = get(job["id"])
        if current and current["status"] == "running" and current.get("attempt") == job.get("attempt"):
            _update(job["id"], status="failed", error=str(exc))


def run_one():
    """Dispatch one queued job. The actual generation runs in its own thread."""
    with _LOCK:
        with closing(_conn()) as c:
            rows = c.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 100").fetchall()
        if not rows:
            return False
        for row in rows:
            job = _row(row)
            preferred_instance = str((job.get("params") or {}).get("_dgxcc_instance") or "")
            preferred_model = str((job.get("params") or {}).get("_dgxcc_model") or "")
            required_image_model = str((job.get("params") or {}).get("_dgxcc_image_model") or "") if job["kind"] == "image" else ""
            instance_key, rec, decision = _choose_instance(job["kind"], preferred_instance, preferred_model, required_image_model)
            if not rec and job.get("auto_prepare") and not preferred_instance:
                _update(job["id"], status="preparing")
                try:
                    _auto_prepare(job["kind"])
                except Exception as exc:
                    _update(job["id"], status="queued", error=f"Auto-prepare failed: {exc}")
                    continue
                _update(job["id"], status="queued", error=None)
                instance_key, rec, decision = _choose_instance(job["kind"], preferred_instance, preferred_model, required_image_model)
            if not rec:
                continue
            node = record_node(rec, load_config())
            job["attempt"] = int(job.get("attempt") or 0) + 1
            _update(
                job["id"], status="running", node=node, workload=instance_key,
                error=None, placement=json.dumps(decision), attempt=job["attempt"],
            )
            thread = threading.Thread(
                target=_execute_dispatched,
                args=(job, instance_key, rec),
                name=f"dgxcc-{job['id']}",
                daemon=True,
            )
            thread.start()
            return True
        return False


def _loop():
    while not _STOP.is_set():
        dispatched = 0
        # Keep dispatching until all compatible nodes are busy or the queue is empty.
        while dispatched < 32 and run_one():
            dispatched += 1
            time.sleep(0.1)
        _STOP.wait(1 if dispatched else 3)


def start_scheduler():
    global _SCHEDULER
    if _SCHEDULER and _SCHEDULER.is_alive():
        return
    _STOP.clear()
    _SCHEDULER = threading.Thread(target=_loop, name="dgxcc-job-scheduler", daemon=True)
    _SCHEDULER.start()


def stop_scheduler():
    _STOP.set()


def requeue_node_jobs(node: str):
    """Return unfinished work from an unavailable node to the shared queue."""
    with closing(_conn()) as c:
        changed = c.execute(
            """UPDATE jobs SET status='queued', node=NULL, workload=NULL, attempt=attempt+1,
            error='Worker became unavailable; job was requeued by the V4 reconciler',
            updated_at=? WHERE node=? AND status IN ('preparing','running')""",
            (datetime.now(timezone.utc).isoformat(), node),
        ).rowcount
        c.commit()
    return changed


def owner_active_count(owner: str):
    with closing(_conn()) as c:
        row = c.execute(
            "SELECT COUNT(*) FROM jobs WHERE owner=? AND status IN ('queued','preparing','running')",
            (owner,),
        ).fetchone()
    return int(row[0])


def queue_summary():
    with closing(_conn()) as c:
        rows = c.execute("SELECT kind,status,COUNT(*) count FROM jobs GROUP BY kind,status").fetchall()
    summary = {}
    for row in rows:
        summary.setdefault(row["kind"], {})[row["status"]] = row["count"]
    return summary

class JobQueue:
    """Stable object-oriented facade for the persistent creative job queue.

    The module-level functions remain the canonical implementation and are used
    by the CLI/web service.  This facade gives regression tests and third-party
    callers one durable API surface without duplicating queue state.
    """

    def submit(self, kind: str, prompt: str, params: dict[str, Any] | None = None, *, auto_prepare: bool = False, owner: str = "admin"):
        return submit(kind, prompt, params, auto_prepare=auto_prepare, owner=owner)

    def get(self, job_id: str):
        return get(job_id)

    def list(self, limit: int = 100):
        return list_jobs(limit)

    def list_jobs(self, limit: int = 100):
        return list_jobs(limit)

    def cancel(self, job_id: str):
        return cancel(job_id)

    def delete(self, job_id: str, *, purge_output: bool = True):
        return delete(job_id, purge_output=purge_output)

    def cleanup(self, *, statuses=("failed", "cancelled"), owner=None, kind=""):
        return cleanup(statuses=statuses, owner=owner, kind=kind)

    def run_one(self):
        return run_one()

    def start(self):
        start_scheduler()
        return self

    def stop(self):
        stop_scheduler()

    def start_scheduler(self):
        start_scheduler()
        return self

    def stop_scheduler(self):
        stop_scheduler()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False
