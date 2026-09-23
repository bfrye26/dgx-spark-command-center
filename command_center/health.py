from __future__ import annotations

import shlex
from dataclasses import dataclass, asdict
from typing import Any

from .config import load_config
from .executor import Node, Executor
from .registry import Registry
from .record_utils import canonical_container_records, record_node

@dataclass
class Finding:
    severity: str
    scope: str
    code: str
    message: str
    repair: str = ""

    def to_dict(self):
        return asdict(self)


def _nodes(cfg=None):
    cfg = cfg or load_config()
    user = cfg["cluster"].get("ssh_user", "")
    return [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]


def _port_list(ex: Executor):
    p = ex.command("ss -ltnp 2>/dev/null || true", timeout=15)
    return p.stdout


def _container_records(rec: dict[str, Any], cfg: dict[str, Any]):
    # Backwards-compatible wrapper used by older callers and release tests.
    return canonical_container_records(rec, cfg)


def scan(cfg=None, registry=None):
    cfg = cfg or load_config()
    registry = registry or Registry()
    findings: list[Finding] = []
    nodes = _nodes(cfg)

    for node in nodes:
        ex = Executor(node)
        if not node.local and not ex.reachable():
            findings.append(Finding("critical", node.name, "ssh", "Worker is not reachable over paired SSH.", "repair-worker"))
            continue

        if ex.command("docker info >/dev/null 2>&1", timeout=20).returncode != 0:
            findings.append(Finding("critical", node.name, "docker", "Docker is installed but not usable by the Command Center user.", "docker-access"))
        if ex.command("nvidia-smi -L >/dev/null 2>&1", timeout=20).returncode != 0:
            findings.append(Finding("critical", node.name, "nvidia", "NVIDIA GPU/driver is not available.", "manual"))

        if node.connectx_interface:
            p = ex.command(f"ip link show {shlex.quote(node.connectx_interface)} 2>/dev/null", timeout=10)
            if p.returncode != 0:
                findings.append(Finding("warning", node.name, "connectx_iface", f"Saved ConnectX interface {node.connectx_interface} no longer exists.", "pair-verify"))
        if node.cluster_ip:
            local_ip = ex.command(
                f"ip -4 -o addr show | grep -F ' {node.cluster_ip}/' >/dev/null 2>&1",
                timeout=10,
            )
            if local_ip.returncode != 0:
                findings.append(Finding("warning", node.name, "connectx_ip", f"Saved ConnectX IP {node.cluster_ip} is not currently assigned on this node.", "pair-verify"))

        ports = _port_list(ex)
        known_ports = {8000: [], 8091: [], 8188: [], 8355: []}
        for line in ports.splitlines():
            for port in known_ports:
                if f":{port} " in line or line.rstrip().endswith(f":{port}"):
                    known_ports[port].append(line.strip())
        for port, rows in known_ports.items():
            if len(rows) > 1:
                findings.append(Finding("warning", node.name, "port_conflict", f"Multiple listeners appear to use port {port}.", "inspect-ports"))

        # A stale Ray container is one that exists but the Ray command itself fails.
        p = ex.command("docker ps --format '{{.Names}}' | grep -E '^node-[0-9]+$' | head -1 || true", timeout=10)
        ray_name = p.stdout.strip()
        if ray_name:
            q = ex.command(f"docker exec {shlex.quote(ray_name)} ray status >/dev/null 2>&1", timeout=20)
            if q.returncode != 0:
                findings.append(Finding("warning", node.name, "stale_ray", f"Ray container {ray_name} is running but ray status fails.", "restart-ray"))

    # Validate registry-managed containers and health URLs.
    for key, rec in registry.state.get("installations", {}).items():
        if not isinstance(rec, dict):
            findings.append(Finding("warning", key, "invalid_record", "The workload registry record is malformed.", "reconcile"))
            continue
        containers = _container_records(rec, cfg)
        for item in containers:
            node = next((n for n in nodes if n.name == item.get("node")), None)
            if not node:
                findings.append(Finding("warning", key, "missing_node", f"Recorded node {item.get('node')} is no longer configured.", "reconcile"))
                continue
            ex = Executor(node)
            p = ex.command(
                f"docker inspect -f '{{{{.State.Status}}}}' {shlex.quote(item['name'])} 2>/dev/null || true",
                timeout=15,
            )
            state = p.stdout.strip()
            if not state:
                findings.append(Finding("warning", key, "missing_container", f"{item['name']} is recorded but missing on {node.name}.", "reinstall-workload"))
            elif state != "running":
                findings.append(Finding("warning", key, "stopped_container", f"{item['name']} is {state} on {node.name}.", "start-workload"))

        endpoint = rec.get("endpoint", "")
        if endpoint and endpoint.startswith("http"):
            # Convert public management URL to localhost on the owning node.
            node_name = rec.get("node") or (containers[0].get("node") if containers else "")
            node = next((n for n in nodes if n.name == node_name), None)
            if node:
                ex = Executor(node)
                url = endpoint.replace(node.management_ip, "127.0.0.1").rstrip("/")
                base = url[:-3] if url.endswith("/v1") else url
                candidates = [base + "/health", url, base + "/v1/models"]
                ok = False
                for cand in candidates:
                    p = ex.command(f"curl -fsS --max-time 3 {shlex.quote(cand)} >/dev/null 2>&1", timeout=8)
                    if p.returncode == 0:
                        ok = True
                        break
                if not ok:
                    findings.append(Finding("warning", key, "health_endpoint", f"Recorded endpoint is not responding: {endpoint}", "restart-workload"))

    if not findings:
        findings.append(Finding("ok", "cluster", "healthy", "No known cluster or workload problems were detected."))
    return [f.to_dict() for f in findings]


def repair(code: str, scope: str = "", cfg=None, registry=None):
    cfg = cfg or load_config()
    registry = registry or Registry()
    nodes = _nodes(cfg)

    if code == "pair-verify":
        from .pairing import verify_flow
        verify_flow()
        return ["Pairing/network verification completed."]
    if code == "repair-worker":
        from .workers import bootstrap_all
        bootstrap_all(force=True, verbose=True)
        return ["Worker bootstrap/repair completed."]
    if code == "docker-access":
        node = next((n for n in nodes if n.name == scope), None)
        if not node:
            raise RuntimeError("Unknown node")
        p = Executor(node).command(
            'sudo -n usermod -aG docker "$USER" && echo "Docker group updated; reconnect/login may be required."',
            timeout=30,
        )
        if p.returncode != 0:
            raise RuntimeError("Passwordless sudo is not available; run sudo usermod -aG docker $USER manually on that node.")
        return [p.stdout.strip()]
    if code == "restart-ray":
        node = next((n for n in nodes if n.name == scope), None)
        if not node:
            raise RuntimeError("Unknown node")
        ex = Executor(node)
        p = ex.command("docker ps --format '{{.Names}}' | grep -E '^node-[0-9]+$' || true", timeout=10)
        for name in p.stdout.splitlines():
            ex.command(f"docker restart {shlex.quote(name)}", timeout=120)
        return [f"Restarted Ray container(s) on {scope}."]
    if code in {"start-workload", "restart-workload", "reinstall-workload"}:
        from .workloads import WorkloadManager
        wm = WorkloadManager(cfg, registry)
        if code == "start-workload":
            return wm.control(scope, "start")
        if code == "restart-workload":
            return wm.control(scope, "restart")
        rec = registry.state.get("installations", {}).get(scope)
        if not rec:
            raise RuntimeError("Unknown workload instance")
        if rec.get("type") == "monitoring":
            return wm.control(scope, "start")
        wid = rec.get("workload_id")
        node_name = record_node(rec, cfg)
        from .manifests import Catalog
        manifest = Catalog().workloads.get(wid)
        if not manifest:
            raise RuntimeError("No manifest exists for this workload")
        return wm.install(manifest, node_name, replace=True)
    raise RuntimeError(f"No automated repair is defined for {code}.")
