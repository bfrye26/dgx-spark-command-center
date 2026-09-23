from __future__ import annotations
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from .executor import Node, Executor

def _num(v):
    try:
        return float(v)
    except Exception:
        return None

def _int(v):
    try:
        return int(v)
    except Exception:
        return None

def collect_node(node: Node):
    ex = Executor(node)
    result = {
        "name": node.name,
        "management_ip": node.management_ip,
        "cluster_ip": node.cluster_ip,
        "connectx_interface": node.connectx_interface,
        "role": node.role,
        "local": node.local,
        "reachable": False,
        "docker_usable": False,
        "nvidia_usable": False,
        "gpu": {},
        "memory": {},
        "disk": {},
        "containers": [],
        "services": {},
        "command_center": {},
        "timestamp": int(time.time()),
    }

    if not node.local and not ex.reachable():
        return result
    result["reachable"] = True

    p = ex.command("docker info >/dev/null 2>&1", timeout=12)
    result["docker_usable"] = p.returncode == 0

    p = ex.command("nvidia-smi -L >/dev/null 2>&1", timeout=12)
    result["nvidia_usable"] = p.returncode == 0

    gpu_cmd = "nvidia-smi --query-gpu=name,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1"
    p = ex.command(gpu_cmd, timeout=12)
    if p.returncode == 0 and p.stdout.strip():
        parts = [x.strip() for x in p.stdout.strip().split(",")]
        if len(parts) >= 4:
            result["gpu"] = {
                "name": parts[0],
                "utilization_pct": _num(parts[1]),
                "temperature_c": _num(parts[2]),
                "power_w": _num(parts[3]),
            }

    p = ex.command("free -b | awk '/^Mem:/ {print $2,$3,$7}'", timeout=10)
    if p.returncode == 0 and p.stdout.strip():
        vals = p.stdout.split()
        if len(vals) >= 3:
            result["memory"] = {
                "total": _int(vals[0]),
                "used": _int(vals[1]),
                "available": _int(vals[2]),
            }

    p = ex.command('df -B1 --output=size,used,avail,target "$HOME" | tail -1', timeout=10)
    if p.returncode == 0 and p.stdout.strip():
        vals = p.stdout.split()
        if len(vals) >= 4:
            result["disk"] = {
                "total": _int(vals[0]),
                "used": _int(vals[1]),
                "available": _int(vals[2]),
                "mount": vals[3],
            }

    p = ex.command("docker ps --format '{{json .}}' 2>/dev/null || true", timeout=12)
    for line in p.stdout.splitlines():
        try:
            c = json.loads(line)
            result["containers"].append({
                "name": c.get("Names"),
                "image": c.get("Image"),
                "status": c.get("Status"),
                "ports": c.get("Ports"),
            })
        except Exception:
            pass

    p = ex.command('cat "$HOME/.local/share/dgx-spark-command-center/app/VERSION" 2>/dev/null || true', timeout=10)
    cc_version = p.stdout.strip()
    p = ex.command('cat "$HOME/.config/dgx-spark-command-center/worker.json" 2>/dev/null || true', timeout=10)
    managed = bool(p.stdout.strip())
    result["command_center"] = {"version": cc_version, "managed_worker": managed}

    names = {c["name"] for c in result["containers"] if c.get("name")}
    result["services"] = {
        "vllm_cluster_node": any(n.startswith("node-") for n in names),
        "vllm_single": "dgx-vllm-single" in names,
        "comfyui": "comfyui" in names,
        "vllm_omni": "dgx-omni" in names,
        "trtllm": "trtllm-multinode" in names,
        "dcgm_exporter": "dgx-dcgm-exporter" in names,
        "node_exporter": "dgx-node-exporter" in names,
        "prometheus": "dgx-prometheus" in names,
        "grafana": "dgx-grafana" in names,
        "open_webui": "open-webui" in names,
    }
    return result

def collect_cluster(nodes):
    if not nodes:
        return []
    out = []
    with ThreadPoolExecutor(max_workers=min(8, len(nodes))) as pool:
        futures = {pool.submit(collect_node, n): n for n in nodes}
        for f in as_completed(futures):
            try:
                out.append(f.result())
            except Exception as e:
                n = futures[f]
                out.append({
                    "name": n.name,
                    "management_ip": n.management_ip,
                    "reachable": False,
                    "error": str(e),
                })
    order = {n.name: i for i, n in enumerate(nodes)}
    out.sort(key=lambda x: order.get(x.get("name", ""), 999))
    return out
