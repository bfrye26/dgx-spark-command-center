"""sparkDash (MiaAI-Lab, Apache-2.0) as a managed live-telemetry service.

It runs unmodified, as its own container on the controller, and is set up
through its own HTTP API. Command Center tells it which Sparks exist and, each
time a model is deployed, which of them serves on which port.
"""
from __future__ import annotations

import json
import re
import shlex
import time

import requests

from .backend_versions import image, versions
from .config import load_config, load_secrets, save_secrets
from .executor import Executor, Node, nodes_from_config
from .registry import Registry
from .util import secret_token

IMAGE = image("sparkdash")
SOURCE = str(versions()["sparkdash_source"])
CONTAINER = "sparkDash"
PORT = 5555
URL = f"http://127.0.0.1:{PORT}"
WORKLOAD_ID = "sparkdash"
CONFIG_DIR = "$HOME/.local/share/dgx-spark-command-center/sparkdash"


def _token() -> str:
    sec = load_secrets()
    if not sec.get("sparkdash_token"):
        sec["sparkdash_token"] = secret_token(24)
        save_secrets(sec)
    return sec["sparkdash_token"]


def _api(method: str, path: str, body=None):
    response = requests.request(method, URL + path, json=body, timeout=15,
                                headers={"Authorization": f"Bearer {_token()}"})
    if response.status_code >= 400:
        raise RuntimeError(f"sparkDash {method} {path}: {response.status_code} {response.text[:300]}")
    return response.json()


def _unit_id(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "-", name)[:64]


def desired_units(nodes: list[Node], installations: dict) -> list[dict]:
    """One unit per Spark, with the role and LLM ports of what is deployed now."""
    ports: dict[str, list[int]] = {n.name: [] for n in nodes}
    head_of: dict[str, tuple[str, str]] = {}
    for rec in installations.values():
        if not isinstance(rec, dict) or not {"chat", "large_llm"} & set(rec.get("capabilities") or []):
            continue
        found = re.search(r":(\d+)(?:/|$)", str(rec.get("endpoint") or ""))
        if not found or rec.get("node") not in ports:
            continue
        ports[rec["node"]].append(int(found.group(1)))
        if rec.get("distributed"):
            for name in rec.get("nodes") or []:
                if name != rec["node"]:
                    head_of[name] = (rec["node"], (rec.get("models") or [""])[0])
    units = []
    for n in nodes:
        unit = {"name": n.name, "isLocal": bool(n.local), "lanIp": n.management_ip,
                "cx7Ip": n.cluster_ip or None, "role": "standalone", "llmMonitoring": bool(ports[n.name])}
        if ports[n.name]:
            unit["llmPorts"] = sorted(set(ports[n.name]))
        if n.name in head_of and not ports[n.name]:
            head, model = head_of[n.name]
            unit.update(role="worker", workerHeadId=_unit_id(head), workerLabel=model.split("/")[-1][:40])
        elif any(head == n.name for head, _ in head_of.values()):
            unit["role"] = "head"
        if not n.local:
            unit["ssh"] = {"host": n.management_ip, "user": n.ssh_user, "auth": "key"}
        units.append({"id": _unit_id(n.name), **unit})
    return units


def sync(cfg=None, registry=None) -> list[str]:
    """Make sparkDash's units match the cluster. Units it has besides are left alone."""
    nodes = nodes_from_config(cfg or load_config())
    units = desired_units(nodes, (registry or Registry()).state.get("installations", {}))
    known = _api("GET", "/api/sparks")
    known = known.get("sparks", []) if isinstance(known, dict) else known
    ids = {str(x.get("id")) for x in known}
    key = load_secrets().get("vllm_api_key")
    # Heads first: a worker refers to its head.
    for unit in sorted(units, key=lambda u: u["role"] == "worker"):
        if unit["id"] in ids:
            _api("PATCH", f"/api/sparks/{unit['id']}", {k: v for k, v in unit.items() if k != "id"})
        else:
            _api("POST", "/api/sparks", unit)
        for port in unit.get("llmPorts", []) if key else []:
            _api("PUT", f"/api/sparks/{unit['id']}/llm-ports/{port}/api-key", {"apiKey": key})
    return [f"{u['name']}: {u['role']}" + (f", port {', '.join(map(str, u['llmPorts']))}" if u.get("llmPorts") else "") for u in units]


def sync_if_installed(cfg, registry):
    """After a deployment. Telemetry must never fail the deployment itself."""
    rec = registry.state.get("installations", {}).get(f"{WORKLOAD_ID}@cluster-monitor")
    if not isinstance(rec, dict):
        return
    try:
        sync(cfg, registry)
    except Exception as exc:
        print(f"  sparkDash was not updated: {exc}", flush=True)


def install(cfg, registry, controller: Node) -> list[str]:
    ex = Executor(controller)
    if ex.command(f"docker pull {shlex.quote(IMAGE)}", timeout=1200).returncode != 0:
        # No published image for this release: build the same tag from source.
        built = ex.command(f"docker build -t {shlex.quote(IMAGE)} {shlex.quote(SOURCE)}", timeout=2400)
        if built.returncode != 0:
            raise RuntimeError("sparkDash could be neither pulled nor built: " + (built.stderr or built.stdout)[-2000:])
    env = f"SPARKDASH_TOKEN={_token()}\nBIND_HOST=127.0.0.1\nPORT={PORT}\nLLM_PORT=8000\nSPARKDASH_ALLOW_OPEN_REMOTE=0\n" \
          "HOST_PROC_PATH=/host/proc\nHOST_SYS_PATH=/host/sys\nHOST_ROOT_PATH=/host/root\n"
    # The mounts and privileges are the ones its own compose file asks for.
    command = f'''set -e
umask 077
mkdir -p "{CONFIG_DIR}/config"
cat >"{CONFIG_DIR}/env"
docker rm -f {CONTAINER} >/dev/null 2>&1 || true
KEY="$HOME/.ssh/dgxcc_ed25519"
docker run -d --name {CONTAINER} --restart unless-stopped --network host --privileged --pid host \\
  --env-file "{CONFIG_DIR}/env" -v "{CONFIG_DIR}/config:/app/config" \\
  -v /proc:/host/proc:ro -v /sys:/host/sys:ro -v /:/host/root:ro \\
  -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \\
  -v /usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1:/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1:ro \\
  $([ -f "$KEY" ] && printf '%s' "-v $KEY:/root/.ssh/id_ed25519:ro") \\
  {shlex.quote(IMAGE)}'''
    p = ex.command(command, timeout=180, input_text=env)
    if p.returncode != 0:
        raise RuntimeError("sparkDash did not start: " + (p.stderr or p.stdout)[-2000:])
    for _ in range(60):
        try:
            _api("GET", "/api/sparks")
            break
        except Exception:
            time.sleep(1)
    else:
        raise RuntimeError("sparkDash did not answer within a minute: "
                           + ex.command(f"docker logs --tail 40 {CONTAINER} 2>&1", timeout=20).stdout[-2000:])
    registry.install(f"{WORKLOAD_ID}@cluster-monitor", {
        "type": "docker", "workload_id": WORKLOAD_ID, "name": "sparkDash", "node": controller.name,
        "containers": [{"node": controller.name, "name": CONTAINER, "image": IMAGE}],
        "models": [], "capabilities": ["monitoring"], "endpoint": URL, "health_path": "/api/health",
    })
    units = sync(cfg, registry)
    return ["sparkDash is ready.", *units, f"Open: {URL} through the SSH tunnel shown on the Connections page.",
            "Access token: sparkdash_token in ~/.config/dgx-spark-command-center/secrets.json"]
