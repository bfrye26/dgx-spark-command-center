from __future__ import annotations

import re
import shlex
from datetime import datetime, timezone
from typing import Any

from .config import load_config
from .executor import Executor, Node
from .inventory import collect_cluster
from .placement import score_nodes
from .registry import Registry
from .resources import cluster_resources, reserve, release, can_fit

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9./:@_-]{0,250}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _nodes(cfg):
    user = cfg.get("cluster", {}).get("ssh_user", "")
    return [Node.from_dict(item, user) for item in cfg.get("cluster", {}).get("nodes", [])]


def validate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError("Workload spec must be an object")
    name = str(spec.get("name") or "").strip()
    image = str(spec.get("image") or "").strip()
    if not _NAME_RE.match(name):
        raise ValueError("name must be 1-63 characters using letters, numbers, dot, dash or underscore")
    if not _IMAGE_RE.match(image):
        raise ValueError("image must be a valid container image reference")
    env = spec.get("env") or {}
    if not isinstance(env, dict) or len(env) > 64:
        raise ValueError("env must be an object with at most 64 entries")
    clean_env = {}
    for key, value in env.items():
        key = str(key)
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            raise ValueError(f"Invalid environment variable name: {key}")
        clean_env[key] = str(value)
    ports = []
    for item in spec.get("ports") or []:
        if isinstance(item, int):
            host = container = item
        elif isinstance(item, dict):
            host, container = int(item.get("host") or 0), int(item.get("container") or item.get("host") or 0)
        else:
            raise ValueError("ports entries must be integers or objects")
        if not (1 <= host <= 65535 and 1 <= container <= 65535):
            raise ValueError("ports must be between 1 and 65535")
        ports.append({"host": host, "container": container})
    volumes = []
    for item in spec.get("volumes") or []:
        if not isinstance(item, dict):
            raise ValueError("volumes entries must be objects")
        source, target = str(item.get("source") or "").strip(), str(item.get("target") or "").strip()
        mode = str(item.get("mode") or "rw").strip().lower()
        if not source.startswith("/") or not target.startswith("/") or mode not in {"ro", "rw"}:
            raise ValueError("volume source/target must be absolute paths and mode must be ro/rw")
        volumes.append({"source": source, "target": target, "mode": mode})
    resources = spec.get("resources") or {}
    memory_gb = max(0.0, float(resources.get("memory_gb") or 0))
    gpu_fraction = max(0.0, min(1.0, float(resources.get("gpu_fraction") or (1.0 if spec.get("gpu", True) else 0))))
    command = spec.get("command") or []
    if isinstance(command, str):
        command = [command]
    if not isinstance(command, list):
        raise ValueError("command must be a list or string")
    capabilities = []
    for value in spec.get("capabilities") or []:
        cap = str(value).strip().lower()
        if not re.match(r"^[a-z0-9_.-]{1,64}$", cap):
            raise ValueError(f"Invalid capability: {cap}")
        if cap not in capabilities:
            capabilities.append(cap)
    models = [str(x).strip() for x in (spec.get("models") or []) if str(x).strip()][:64]
    routes_raw = spec.get("gateway_routes") or {}
    if not isinstance(routes_raw, dict) or len(routes_raw) > 32:
        raise ValueError("gateway_routes must be an object with at most 32 entries")
    gateway_routes = {}
    for key, value in routes_raw.items():
        cap = str(key).strip().lower()
        route = str(value or "").strip()
        if cap not in capabilities:
            raise ValueError(f"gateway route capability is not registered: {cap}")
        if not route.startswith("/") or len(route) > 200:
            raise ValueError(f"gateway route for {cap} must start with /")
        gateway_routes[cap] = route
    endpoint_path = str(spec.get("endpoint_path") or "").strip()
    health_path = str(spec.get("health_path") or "").strip()
    for label, value in (("endpoint_path", endpoint_path), ("health_path", health_path)):
        if value and (not value.startswith("/") or len(value) > 200):
            raise ValueError(f"{label} must be empty or start with /")
    return {
        "name": name, "image": image, "command": [str(x) for x in command], "env": clean_env,
        "ports": ports, "volumes": volumes,
        "resources": {"memory_gb": memory_gb, "gpu_fraction": gpu_fraction},
        "gpu": bool(spec.get("gpu", True)), "restart": str(spec.get("restart") or "unless-stopped"),
        "node": str(spec.get("node") or "").strip(), "capabilities": capabilities, "models": models,
        "gateway_routes": gateway_routes, "endpoint_path": endpoint_path, "health_path": health_path,
        "template_id": str(spec.get("template_id") or "").strip()[:80],
    }


def plan(spec: dict[str, Any], cfg=None) -> dict[str, Any]:
    spec = validate_spec(spec)
    cfg = cfg or load_config()
    nodes = _nodes(cfg)
    snapshots = collect_cluster(nodes)
    resource_state = cluster_resources(cfg, snapshots)
    req = {
        "memory_gb": spec["resources"]["memory_gb"],
        "gpu_fraction": spec["resources"]["gpu_fraction"],
        "ports": [x["host"] for x in spec["ports"]],
    }
    candidates = []
    for row in resource_state["nodes"]:
        ok, blockers = can_fit(row, req)
        candidates.append({**row, "eligible": ok, "blockers": blockers})
    # Reuse the existing explainable placement score as a tie-breaker among eligible nodes.
    synthetic = {"id": f"universal:{spec['name']}", "models": [], "resources": req}
    ranking = {x["node"]: x for x in score_nodes(synthetic, snapshots, [], set())}
    for row in candidates:
        rank = ranking.get(row["name"], {})
        row["score"] = rank.get("score", 0)
        row["reasons"] = rank.get("reasons", [])
        row["penalties"] = rank.get("penalties", []) + list(row["blockers"])
    candidates.sort(key=lambda x: (not x["eligible"], -float(x.get("score") or 0), x["name"]))
    requested = spec.get("node")
    selected = next((x for x in candidates if x["eligible"] and (not requested or x["name"] == requested)), None)
    if requested and not selected:
        requested_row = next((x for x in candidates if x["name"] == requested), None)
        if requested_row:
            return {"spec": spec, "selected": None, "candidates": candidates, "error": "; ".join(requested_row["blockers"]) or "node is not eligible"}
    return {"spec": spec, "selected": selected, "candidates": candidates}


def deploy(spec: dict[str, Any], cfg=None, registry: Registry | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    registry = registry or Registry()
    decision = plan(spec, cfg)
    spec = decision["spec"]
    selected = decision.get("selected")
    if not selected:
        raise RuntimeError(decision.get("error") or "No Spark has enough schedulable resources for this workload")
    node_name = selected["name"]
    node = next((n for n in _nodes(cfg) if n.name == node_name), None)
    if not node:
        raise RuntimeError(f"Unknown node {node_name}")
    ident = f"universal:{spec['name']}"
    container = f"dgxcc-{spec['name']}"
    port_list = [x["host"] for x in spec["ports"]]
    reserve(ident, node_name, memory_gb=spec["resources"]["memory_gb"], gpu_fraction=spec["resources"]["gpu_fraction"], ports=port_list, kind="universal")
    ex = Executor(node)
    try:
        pulled = ex.command(f"docker pull {shlex.quote(spec['image'])}", timeout=2400)
        if pulled.returncode != 0:
            raise RuntimeError((pulled.stderr or pulled.stdout).strip() or "docker pull failed")
        ex.command(f"docker rm -f {shlex.quote(container)} >/dev/null 2>&1 || true", timeout=60)
        args = ["docker", "run", "-d", "--name", container, "--restart", spec["restart"], "--label", "dgxcc.managed=true", "--label", f"dgxcc.instance={ident}"]
        if spec["gpu"]:
            args += ["--gpus", "all"]
        for key, value in spec["env"].items():
            args += ["-e", f"{key}={value}"]
        for item in spec["ports"]:
            args += ["-p", f"{item['host']}:{item['container']}"]
        for item in spec["volumes"]:
            args += ["-v", f"{item['source']}:{item['target']}:{item['mode']}"]
        args.append(spec["image"])
        args += spec["command"]
        cmd = " ".join(shlex.quote(str(x)) for x in args)
        result = ex.command(cmd, timeout=180)
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout).strip() or "docker run failed")
        endpoint = None
        if spec["ports"]:
            endpoint = f"http://{node.management_ip}:{spec['ports'][0]['host']}{spec['endpoint_path']}"
        record = {
            "type": "universal", "workload_id": "universal-container", "name": spec["name"], "node": node_name,
            "containers": [{"node": node_name, "name": container, "image": spec["image"]}],
            "image": spec["image"], "command": spec["command"], "ports": spec["ports"], "volumes": spec["volumes"],
            "resources": spec["resources"], "capabilities": spec["capabilities"], "models": spec["models"],
            "gateway_routes": spec["gateway_routes"], "health_path": spec["health_path"], "template_id": spec["template_id"],
            "endpoint": endpoint, "placement": decision, "created_at": _now(), "universal": True,
        }
        registry.install(ident, record)
        try:
            from .events import emit as emit_event
            emit_event("workload.deployed", f"Universal workload deployed: {spec['name']}", f"{spec['image']} is running on {node_name}.", details={"instance": ident, "node": node_name, "endpoint": endpoint, "capabilities": spec["capabilities"]}, source="universal-workloads")
        except Exception:
            pass
        return {"instance": ident, "record": record, "placement": decision}
    except Exception as exc:
        release(ident)
        try:
            from .events import emit as emit_event
            emit_event("workload.deploy_failed", f"Universal workload deployment failed: {spec.get('name') or ident}", str(exc), severity="error", details={"instance": ident, "image": spec.get("image")}, source="universal-workloads")
        except Exception:
            pass
        raise


def remove(instance: str, cfg=None, registry: Registry | None = None) -> dict[str, Any]:
    cfg = cfg or load_config(); registry = registry or Registry()
    rec = registry.state.get("installations", {}).get(instance)
    if not isinstance(rec, dict) or rec.get("type") != "universal":
        raise KeyError(instance)
    node = next((n for n in _nodes(cfg) if n.name == rec.get("node")), None)
    if node:
        for item in rec.get("containers") or []:
            Executor(node).command(f"docker rm -f {shlex.quote(str(item.get('name') or ''))} >/dev/null 2>&1 || true", timeout=120)
    release(instance)
    registry.remove(instance)
    try:
        from .events import emit as emit_event
        emit_event("workload.removed", f"Universal workload removed: {rec.get('name') or instance}", f"{instance} was removed and its reservations were released.", details={"instance": instance, "node": rec.get("node")}, source="universal-workloads")
    except Exception:
        pass
    return {"instance": instance, "removed": True}


def list_universal(registry: Registry | None = None) -> list[dict[str, Any]]:
    registry = registry or Registry()
    return [{"instance": key, **dict(rec)} for key, rec in registry.state.get("installations", {}).items() if isinstance(rec, dict) and rec.get("type") == "universal"]
