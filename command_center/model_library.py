from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from .config import load_config
from .executor import Node, Executor
from .registry import Registry
from .hf_auth import explain_download_error
from .backend_versions import image as backend_image, capture_digest

PAIR_KEY = Path.home() / ".ssh" / "dgxcc_ed25519"


def _nodes(cfg=None):
    cfg = cfg or load_config()
    user = cfg["cluster"].get("ssh_user", "")
    return [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]


def _model_rows(node: Node) -> list[dict[str, Any]]:
    ex = Executor(node)
    script = r'''base="$HOME/.cache/huggingface/hub"
[ -d "$base" ] || exit 0
for d in "$base"/models--*; do
  [ -d "$d" ] || continue
  name="${d##*/models--}"
  model="${name/--//}"
  bytes=$(du -sb "$d" 2>/dev/null | awk '{print $1}')
  mtime=$(stat -c %Y "$d" 2>/dev/null || echo 0)
  printf '%s\t%s\t%s\t%s\n' "$model" "$d" "${bytes:-0}" "$mtime"
done'''
    p = ex.command(script, timeout=120)
    out = []
    for line in p.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        model, path, size, mtime = parts
        try:
            size_i = int(size)
        except Exception:
            size_i = 0
        try:
            mtime_i = int(mtime)
        except Exception:
            mtime_i = 0
        out.append({
            "id": model,
            "node": node.name,
            "path": path,
            "size_bytes": size_i,
            "mtime": mtime_i,
        })
    return out


def running_models(node: Node) -> set[str]:
    ex = Executor(node)
    p = ex.command("docker ps -q 2>/dev/null || true", timeout=15)
    models: set[str] = set()
    for cid in p.stdout.splitlines():
        q = ex.command(
            f"docker inspect {shlex.quote(cid)} --format '{{{{json .Config.Cmd}}}}' 2>/dev/null || true",
            timeout=15,
        )
        text = q.stdout
        for prefix in ("Qwen/", "Wan-AI/", "nvidia/"):
            idx = text.find(prefix)
            if idx >= 0:
                tail = text[idx:]
                token = tail.split('"', 1)[0].split(',', 1)[0].split(' ', 1)[0]
                models.add(token.strip())
    return models


def library(cfg=None, registry=None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    registry = registry or Registry()
    refs = registry.state.get("models", {})
    rows = []
    for node in _nodes(cfg):
        ex = Executor(node)
        if not node.local and not ex.reachable():
            continue
        active = running_models(node)
        for row in _model_rows(node):
            meta = refs.get(row["id"], {})
            if not isinstance(meta, dict):
                meta = {}
            owners = meta.get("owners", [])
            if isinstance(owners, str):
                owners = [owners] if owners else []
            elif not isinstance(owners, list):
                owners = []
            row["owners"] = list(owners)
            row["last_used"] = meta.get("last_used")
            row["running"] = row["id"] in active
            row["safe_to_remove"] = not row["running"] and not row["owners"]
            rows.append(row)
    counts = {}
    for row in rows:
        counts[row["id"]] = counts.get(row["id"], 0) + 1
    for row in rows:
        row["copies"] = counts[row["id"]]
        row["duplicate"] = row["copies"] > 1
    return rows


def find_model(node_name: str, model: str, cfg=None):
    for row in library(cfg):
        if row["node"] == node_name and row["id"] == model:
            return row
    return None


def remove_model(node_name: str, model: str, *, force=False, cfg=None):
    cfg = cfg or load_config()
    row = find_model(node_name, model, cfg)
    if not row:
        raise RuntimeError(f"{model} is not cached on {node_name}")
    if (row.get("running") or row.get("owners")) and not force:
        raise RuntimeError("Model is in use or referenced. Use force only after stopping/removing dependent workloads.")
    node = next(n for n in _nodes(cfg) if n.name == node_name)
    p = Executor(node).command(f"rm -rf -- {shlex.quote(row['path'])}", timeout=600)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())
    return f"Removed {model} from {node_name}"


def replicate_model(source_node: str, target_node: str, model: str, cfg=None):
    cfg = cfg or load_config()
    nodes = {n.name: n for n in _nodes(cfg)}
    if source_node not in nodes or target_node not in nodes:
        raise RuntimeError("Unknown source or target node")
    src = find_model(source_node, model, cfg)
    if not src:
        raise RuntimeError(f"{model} is not cached on {source_node}")
    target = nodes[target_node]
    target_path = src["path"]
    # Use a controller-side streamed tar. This works for local->remote,
    # remote->local and remote->remote without requiring worker-to-worker SSH.
    src_node = nodes[source_node]
    src_cmd = ["bash", "-lc", f"tar -C {shlex.quote(str(Path(src['path']).parent))} -cf - {shlex.quote(Path(src['path']).name)}"]
    if not src_node.local:
        src_cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-i", str(PAIR_KEY), f"{src_node.ssh_user}@{src_node.management_ip}",
            f"tar -C {shlex.quote(str(Path(src['path']).parent))} -cf - {shlex.quote(Path(src['path']).name)}",
        ]
    if target.local:
        dst_cmd = ["bash", "-lc", f"mkdir -p {shlex.quote(str(Path(target_path).parent))}; tar -C {shlex.quote(str(Path(target_path).parent))} -xf -"]
    else:
        remote = f"mkdir -p {shlex.quote(str(Path(target_path).parent))}; tar -C {shlex.quote(str(Path(target_path).parent))} -xf -"
        dst_cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-i", str(PAIR_KEY), f"{target.ssh_user}@{target.management_ip}", remote,
        ]
    producer = subprocess.Popen(src_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    consumer = subprocess.Popen(dst_cmd, stdin=producer.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    producer.stdout.close()
    cout, cerr = consumer.communicate(timeout=3600)
    perr = producer.stderr.read() if producer.stderr else b""
    producer.wait(timeout=30)
    if producer.returncode != 0 or consumer.returncode != 0:
        raise RuntimeError((perr + cerr).decode("utf-8", errors="ignore")[-2000:])
    return f"Copied {model} from {source_node} to {target_node}"


def move_model(source_node: str, target_node: str, model: str, cfg=None):
    """Copy, verify through inventory, then remove the source cache."""
    cfg = cfg or load_config()
    replicate_model(source_node, target_node, model, cfg)
    copied = find_model(target_node, model, cfg)
    if not copied:
        raise RuntimeError("The target cache could not be verified; the source copy was preserved")
    source = find_model(source_node, model, cfg)
    if not source:
        return f"Verified {model} on {target_node}; source copy was already absent"
    if source.get("running") or source.get("owners"):
        return f"Verified {model} on {target_node}; source copy was preserved because it is still in use"
    remove_model(source_node, model, cfg=cfg)
    return f"Moved {model} from {source_node} to {target_node}"


def placement_advice(model: str, target_node: str | None = None, cfg=None):
    """Explain whether the control plane should route, replicate, or download."""
    rows = [row for row in library(cfg) if row.get("id") == model]
    locations = sorted({row["node"] for row in rows})
    target_copy = next((row for row in rows if row["node"] == target_node), None)
    if target_copy:
        return {"action": "route", "model": model, "target": target_node, "locations": locations,
                "reason": "The requested target already has a local cache, so no transfer is needed."}
    if rows and target_node:
        source = min(rows, key=lambda row: (not row.get("running"), row.get("size_bytes") or 0, row["node"]))
        return {"action": "replicate", "model": model, "source": source["node"], "target": target_node,
                "locations": locations, "size_bytes": source.get("size_bytes") or 0,
                "reason": "A verified cluster cache exists; controller-streamed replication avoids a second registry download."}
    if rows:
        return {"action": "route", "model": model, "target": rows[0]["node"], "locations": locations,
                "reason": "Route work to an existing cache. Replicate only when queue pressure or locality justifies another copy."}
    return {"action": "download", "model": model, "target": target_node, "locations": [],
            "reason": "No cluster cache was found; place a fresh download on the highest-scoring eligible Spark."}


def download_model(node_name: str, model: str, cfg=None):
    """Prefetch a Hugging Face model to a Spark without starting a workload."""
    cfg = cfg or load_config()
    nodes = {n.name: n for n in _nodes(cfg)}
    node = nodes.get(node_name)
    if not node:
        raise RuntimeError("Unknown node")
    from .config import load_secrets
    token = str(load_secrets().get("hf_token", "") or "")
    image = backend_image("vllm_image")
    cmd = (
        'IFS= read -r HF_TOKEN || true; export HF_TOKEN; '
        'mkdir -p "$HOME/.cache/huggingface" && '
        f"docker pull {shlex.quote(image)} && "
        f"docker run --rm -e HF_TOKEN -e MODEL={shlex.quote(model)} "
        '-v "$HOME/.cache/huggingface:/root/.cache/huggingface" '
        f"--entrypoint /bin/bash {shlex.quote(image)} -lc 'hf download \"$MODEL\"'"
    )
    p = Executor(node).command(cmd, timeout=10800, input_text=token + "\n")
    if p.returncode != 0:
        raise RuntimeError(explain_download_error((p.stderr or p.stdout), model))
    capture_digest(node, "vllm_image", image)
    return f"Downloaded {model} to {node_name}"
