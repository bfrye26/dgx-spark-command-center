from __future__ import annotations

import json
import shlex
from datetime import datetime, timezone

from .executor import Node, Executor
from .registry import Registry

KNOWN_DIRS = [
    ("~/dgx-spark-cluster-kit", "installer_dir", "Old numbered cluster kit"),
    ("~/dgx-spark-interactive-installer", "installer_dir", "Interactive installer v1"),
    ("~/dgx-spark-ai-manager-v2", "installer_dir", "AI Manager v2/v2.1"),
    ("~/dgx-cluster", "runtime_dir", "Legacy vLLM cluster configuration/runtime"),
    ("~/dgx-comfyui", "runtime_dir", "Legacy ComfyUI workspace"),
]

KNOWN_CONFIGS = [
    ("~/.config/dgx-spark-installer", "legacy_config", "v1/v2 persistent configuration"),
]

KNOWN_ARCHIVE_GLOBS = [
    "~/dgx-spark-cluster-kit*.zip",
    "~/dgx-spark-interactive-installer*.zip",
    "~/dgx-spark-ai-manager-v2*.zip",
]

KNOWN_LEGACY_MODELS = {
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen-Image-2.1",
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    "nvidia/Qwen3-235B-A22B-FP4",
    "nvidia/Qwen3.6-35B-A3B-NVFP4",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
}

KNOWN_CONTAINERS = {
    "dgx-vllm-single": ("qwen38-vllm-single", "Standalone vLLM"),
    "comfyui": ("nvidia-comfyui", "ComfyUI"),
    "dgx-omni": ("legacy-vllm-omni", "vLLM-Omni"),
    "trtllm-multinode": ("qwen3-235b-trtllm", "TensorRT-LLM"),
    "open-webui": ("legacy-open-webui", "Open WebUI"),
}

KNOWN_TMUX = {
    "dgx-ray-head": ("qwen38-vllm-cluster", "Ray head session"),
    "dgx-ray-worker": ("qwen38-vllm-cluster", "Ray worker session"),
    "dgx-vllm-api": ("qwen38-vllm-cluster", "vLLM API session"),
    "dgx-trtllm-api": ("qwen3-235b-trtllm", "TensorRT-LLM API session"),
}

KNOWN_IMAGE_HINTS = [
    "nvcr.io/nvidia/vllm",
    "vllm/vllm-omni",
    "nvcr.io/nvidia/tensorrt-llm",
    "ghcr.io/open-webui/open-webui",
    "comfyui",
]

def _run_json(ex: Executor, command: str, timeout: int = 30):
    p = ex.command(command, timeout=timeout)
    if p.returncode != 0 or not p.stdout.strip():
        return []
    out = []
    for line in p.stdout.splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out

def _size(ex: Executor, path: str):
    p = ex.command(
        f"du -sb {shlex.quote(path)} 2>/dev/null | awk '{{print $1}}'",
        timeout=30,
    )
    try:
        return int(p.stdout.strip())
    except Exception:
        return None

def _inspect_container(ex: Executor, name: str):
    p = ex.command(
        f"docker inspect {shlex.quote(name)} --format '{{{{json .}}}}' 2>/dev/null",
        timeout=20,
    )
    if p.returncode != 0 or not p.stdout.strip():
        return {}
    try:
        return json.loads(p.stdout)
    except Exception:
        return {}

def _model_from_cmd(inspect: dict) -> str:
    cfg = inspect.get("Config") or {}
    cmd = cfg.get("Cmd") or []
    args = [str(x) for x in cmd]
    for i, token in enumerate(args):
        if token == "serve" and i + 1 < len(args):
            nxt = args[i + 1]
            if "/" in nxt and not nxt.startswith("--"):
                return nxt
    for token in args:
        if "/" in token and (
            token.startswith("Qwen/")
            or token.startswith("Wan-AI/")
            or token.startswith("nvidia/")
        ):
            return token
    return ""

def _workload_from_container(name: str, inspect: dict) -> str:
    if name.startswith("node-"):
        return "qwen38-vllm-cluster"
    known = KNOWN_CONTAINERS.get(name)
    if known:
        if name == "dgx-omni":
            model = _model_from_cmd(inspect)
            if model == "Qwen/Qwen-Image-2.1":
                return "qwen-image21-omni"
            if "Wan2.2-T2V" in model:
                return "wan22-t2v-omni"
            if "Wan2.2-I2V" in model:
                return "wan22-i2v-omni"
        return known[0]
    return "legacy-container"

def scan_node(node: Node) -> dict:
    ex = Executor(node)
    result = {
        "node": node.name,
        "management_ip": node.management_ip,
        "reachable": node.local or ex.reachable(),
        "assets": [],
    }
    if not result["reachable"]:
        return result

    for path, kind, label in KNOWN_DIRS + KNOWN_CONFIGS:
        p = ex.command(
            f'p={path}; if [ -e "$p" ]; then printf "%s\\n" "$p"; fi',
            timeout=10,
        )
        actual = p.stdout.strip()
        if actual:
            result["assets"].append({
                "id": f"{node.name}:{kind}:{actual}",
                "node": node.name,
                "kind": kind,
                "label": label,
                "resource": actual,
                "size_bytes": _size(ex, actual),
                "safety": (
                    "safe_cleanup" if kind in {"installer_dir", "legacy_config"}
                    else "review"
                ),
                "running": False,
                "adoptable": True,
                "remove_action": "path",
            })

    # Old ZIP archives copied to the Spark are safe to remove after adoption.
    archive_cmd = (
        "for f in "
        + " ".join(KNOWN_ARCHIVE_GLOBS)
        + '; do [ -f "$f" ] && printf "%s\\n" "$f"; done'
    )
    p = ex.command(archive_cmd, timeout=10)
    for archive in sorted(set(p.stdout.splitlines())):
        result["assets"].append({
            "id": f"{node.name}:legacy_archive:{archive}",
            "node": node.name,
            "kind": "legacy_archive",
            "label": archive.rsplit("/", 1)[-1],
            "resource": archive,
            "size_bytes": _size(ex, archive),
            "safety": "safe_cleanup",
            "running": False,
            "adoptable": True,
            "remove_action": "path",
        })

    referenced_models = set(KNOWN_LEGACY_MODELS)

    # Read model handles from the old manager configuration when present.
    legacy_cfg = ex.command(
        'cfg="$HOME/.config/dgx-spark-installer/config.env"; '
        '[ -f "$cfg" ] && grep -E "^(MODEL_HANDLE|OMNI_MODEL|TRTLLM_MODEL)=" "$cfg" || true',
        timeout=10,
    )
    for line in legacy_cfg.stdout.splitlines():
        if "=" not in line:
            continue
        value = line.split("=", 1)[1].strip().strip('"').strip("'").replace("\\ ", " ")
        if "/" in value:
            referenced_models.add(value)

    containers = _run_json(
        ex,
        "docker ps -a --format '{{json .}}' 2>/dev/null || true",
        timeout=20,
    )
    for c in containers:
        name = c.get("Names") or ""
        image = c.get("Image") or ""
        if not (
            name in KNOWN_CONTAINERS
            or name.startswith("node-")
            or any(h in image for h in KNOWN_IMAGE_HINTS)
        ):
            continue
        inspect = _inspect_container(ex, name)
        model = _model_from_cmd(inspect)
        if model:
            referenced_models.add(model)
        status = str(c.get("Status", ""))
        result["assets"].append({
            "id": f"{node.name}:container:{name}",
            "node": node.name,
            "kind": "container",
            "label": name,
            "resource": name,
            "image": image,
            "status": status,
            "running": status.lower().startswith("up"),
            "model": model,
            "workload_id": _workload_from_container(name, inspect),
            "safety": "active_workload",
            "adoptable": True,
            "remove_action": "container",
        })

    p = ex.command("tmux list-sessions -F '#{session_name}' 2>/dev/null || true", timeout=10)
    for session in p.stdout.splitlines():
        if session not in KNOWN_TMUX:
            continue
        wid, label = KNOWN_TMUX[session]
        result["assets"].append({
            "id": f"{node.name}:tmux:{session}",
            "node": node.name,
            "kind": "tmux",
            "label": label,
            "resource": session,
            "workload_id": wid,
            "running": True,
            "safety": "active_workload",
            "adoptable": True,
            "remove_action": "tmux",
        })

    model_cmd = (
        'base="$HOME/.cache/huggingface/hub"; '
        '[ -d "$base" ] || exit 0; '
        "find \"$base\" -maxdepth 1 -mindepth 1 -type d "
        "-name 'models--*' -printf '%p\\n' | sort"
    )
    p = ex.command(model_cmd, timeout=30)
    for model_path in p.stdout.splitlines():
        base = model_path.rsplit("/", 1)[-1]
        model = base[len("models--"):].replace("--", "/", 1) if base.startswith("models--") else base
        if model not in referenced_models:
            continue
        result["assets"].append({
            "id": f"{node.name}:model:{model}",
            "node": node.name,
            "kind": "model_cache",
            "label": model,
            "resource": model_path,
            "model": model,
            "size_bytes": _size(ex, model_path),
            "running": False,
            "safety": "shared_data",
            "adoptable": True,
            "remove_action": "path",
        })

    images = _run_json(
        ex,
        "docker images --format '{{json .}}' 2>/dev/null || true",
        timeout=30,
    )
    for image in images:
        repo = image.get("Repository") or ""
        tag = image.get("Tag") or ""
        ref = f"{repo}:{tag}" if tag and tag != "<none>" else repo
        if not ref or not any(h in ref for h in KNOWN_IMAGE_HINTS):
            continue
        result["assets"].append({
            "id": f"{node.name}:image:{ref}",
            "node": node.name,
            "kind": "docker_image",
            "label": ref,
            "resource": ref,
            "size": image.get("Size", ""),
            "running": False,
            "safety": "shared_runtime",
            "adoptable": True,
            "remove_action": "image",
        })

    return result

def scan_cluster(nodes: list[Node]) -> dict:
    return {
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "nodes": [scan_node(n) for n in nodes],
    }

def flattened(scan: dict):
    out = []
    for n in scan.get("nodes", []):
        out.extend(n.get("assets", []))
    return out

def adopt(scan: dict, registry: Registry) -> dict:
    assets = flattened(scan)

    # Refresh reachable nodes, but keep previously adopted resources for nodes
    # that were offline during this scan.
    adopted = dict(registry.state.get("legacy_assets") or {})
    reachable_nodes = {
        n.get("node")
        for n in scan.get("nodes", [])
        if n.get("reachable")
    }
    if reachable_nodes:
        adopted = {
            asset_id: asset
            for asset_id, asset in adopted.items()
            if asset.get("node") not in reachable_nodes
        }

    for a in assets:
        adopted[a["id"]] = {
            **a,
            "source": "legacy-v1-v2",
            "adopted_at": datetime.now(timezone.utc).isoformat(),
            "managed_by_v3": True,
        }
        if a.get("kind") == "model_cache" and a.get("model"):
            registry.model_ref(
                a["model"],
                owner=f"legacy:{a['node']}",
                path=a.get("resource", ""),
                node=a["node"],
                external=False,
            )

    registry.state["legacy_assets"] = adopted
    registry.state["legacy_scan"] = {
        "scanned_at": scan.get("scanned_at"),
        "asset_count": len(assets),
    }

    grouped = {}
    for a in adopted.values():
        wid = a.get("workload_id")
        if not wid:
            continue
        rec = grouped.setdefault(wid, {
            "type": "legacy_adopted_workload",
            "source": "legacy-v1-v2",
            "containers": [],
            "tmux": [],
            "models": [],
            "nodes": [],
            "adopted": True,
        })
        if a["node"] not in rec["nodes"]:
            rec["nodes"].append(a["node"])
        if a.get("kind") == "container":
            rec["containers"].append({
                "node": a["node"],
                "name": a["resource"],
                "image": a.get("image", ""),
            })
            if a.get("model") and a["model"] not in rec["models"]:
                rec["models"].append(a["model"])
        elif a.get("kind") == "tmux":
            rec["tmux"].append({
                "node": a["node"],
                "name": a["resource"],
            })

    # Remove stale adopted workload records and then refresh those still found.
    for wid, current in list(registry.state["installations"].items()):
        if current.get("source") == "legacy-v1-v2" and wid not in grouped:
            registry.state["installations"].pop(wid, None)

    for wid, rec in grouped.items():
        current = registry.state["installations"].get(wid)
        if not current or current.get("source") == "legacy-v1-v2":
            registry.state["installations"][wid] = rec

    registry.event("legacy_adopt", {
        "assets": len(assets),
        "workloads": sorted(grouped),
    })
    registry.save()
    return {"assets": len(assets), "workloads": sorted(grouped)}

def list_adopted(registry: Registry):
    return list((registry.state.get("legacy_assets") or {}).values())

def _node_map(nodes: list[Node]):
    return {n.name: n for n in nodes}

def remove_asset(
    asset_id: str,
    nodes: list[Node],
    registry: Registry,
    *,
    allow_shared: bool = False,
    allow_compatibility: bool = False,
    stop_running: bool = False,
) -> str:
    assets = registry.state.get("legacy_assets") or {}
    asset = assets.get(asset_id)
    if not asset:
        raise KeyError(asset_id)

    safety = asset.get("safety")
    if safety in {"shared_data", "shared_runtime"} and not allow_shared:
        raise RuntimeError("Shared data/runtime needs explicit shared removal.")
    if safety == "compatibility_required" and not allow_compatibility:
        raise RuntimeError("Compatibility configuration needs explicit compatibility removal.")
    if safety == "active_workload" and asset.get("running") and not stop_running:
        raise RuntimeError("Running workload needs explicit stop/removal confirmation.")

    node = _node_map(nodes).get(asset["node"])
    if not node:
        raise RuntimeError(f"Node {asset['node']} is not configured.")

    ex = Executor(node)
    resource = asset["resource"]
    action = asset.get("remove_action")

    if action == "container":
        p = ex.command(f"docker rm -f {shlex.quote(resource)}", timeout=120)
    elif action == "tmux":
        p = ex.command(
            f"tmux kill-session -t {shlex.quote(resource)} 2>/dev/null || true",
            timeout=30,
        )
    elif action == "image":
        p = ex.command(f"docker image rm {shlex.quote(resource)}", timeout=300)
    elif action == "path":
        p = ex.command(f"rm -rf -- {shlex.quote(resource)}", timeout=300)
    else:
        raise RuntimeError(f"Unknown remove action: {action}")

    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())

    if asset.get("kind") == "model_cache" and asset.get("model"):
        registry.model_unref(asset["model"], f"legacy:{asset['node']}")

    assets.pop(asset_id, None)
    registry.state["legacy_assets"] = assets

    # Keep adopted workload records synchronized with the remaining legacy
    # resources. When the final service/session for an adopted workload is
    # removed, its adopted installation record disappears as well.
    wid = asset.get("workload_id")
    if wid:
        remaining = [
            a for a in assets.values()
            if a.get("workload_id") == wid
            and a.get("kind") in {"container", "tmux"}
        ]
        rec = registry.state["installations"].get(wid)
        if rec and rec.get("source") == "legacy-v1-v2":
            if not remaining:
                registry.state["installations"].pop(wid, None)
            else:
                rec["containers"] = [
                    {
                        "node": a["node"],
                        "name": a["resource"],
                        "image": a.get("image", ""),
                    }
                    for a in remaining
                    if a.get("kind") == "container"
                ]
                rec["tmux"] = [
                    {"node": a["node"], "name": a["resource"]}
                    for a in remaining
                    if a.get("kind") == "tmux"
                ]

    registry.event("legacy_remove_asset", {"id": asset_id})
    registry.save()
    return f"Removed {asset['kind']} {asset['label']} from {asset['node']}"

def remove_all_safe(nodes: list[Node], registry: Registry):
    results = []
    for asset in list_adopted(registry):
        if asset.get("safety") != "safe_cleanup":
            continue
        try:
            results.append(remove_asset(asset["id"], nodes, registry))
        except Exception as e:
            results.append(f"{asset['id']}: {e}")
    return results
