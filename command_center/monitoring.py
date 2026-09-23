from __future__ import annotations

import json
import shlex
import time

import requests

from .backend_versions import image
from .config import save_secrets
from .executor import Executor
from .paths import GENERATED_DIR
from .util import secret_token

DCGM_IMAGE = image("dcgm_exporter")
NODE_IMAGE = image("node_exporter")
PROM_IMAGE = image("prometheus")
GRAFANA_IMAGE = image("grafana")
DCGM_DASHBOARD_URL = "https://raw.githubusercontent.com/NVIDIA/dcgm-exporter/main/grafana/dcgm-exporter-dashboard.json"


def _detail(result) -> str:
    return ((getattr(result, "stderr", "") or "") + "\n" + (getattr(result, "stdout", "") or "")).strip()[-1500:]


def _pull(ex: Executor, image_ref: str, label: str, timeout: int = 900):
    result = ex.command(f"docker pull {shlex.quote(image_ref)}", timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"Could not pull {label} image {image_ref}: {_detail(result)}")
    return result


def _container_running(ex: Executor, name: str) -> bool:
    result = ex.command(
        f"docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(name)} 2>/dev/null || true",
        timeout=20,
    )
    return result.stdout.strip().lower() == "true"


def _container_logs(ex: Executor, name: str) -> str:
    result = ex.command(f"docker logs --tail 120 {shlex.quote(name)} 2>&1 || true", timeout=30)
    return result.stdout.strip()[-5000:]


def _wait_running(ex: Executor, name: str, attempts: int = 12, delay: float = 0.5) -> bool:
    for _ in range(attempts):
        if _container_running(ex, name):
            return True
        time.sleep(delay)
    return False


def install_exporters(nodes, cfg):
    """Ensure DCGM + Node Exporter exist on every reachable Spark.

    Images are pulled before an existing exporter is replaced. This prevents a
    bad/missing image tag from destroying a previously healthy exporter.
    """
    messages = []
    mon = cfg["monitoring"]
    for n in nodes:
        ex = Executor(n)
        if not n.local and not ex.reachable():
            messages.append(f"{n.name}: unreachable, exporters skipped")
            continue
        try:
            _pull(ex, DCGM_IMAGE, "DCGM exporter")
            _pull(ex, NODE_IMAGE, "Node Exporter")
        except Exception as exc:
            messages.append(f"{n.name}: exporter image error: {exc}")
            continue

        bind = n.management_ip or "0.0.0.0"
        dcgm_cmd = (
            "docker rm -f dgx-dcgm-exporter >/dev/null 2>&1 || true; "
            f"docker run -d --name dgx-dcgm-exporter --restart unless-stopped "
            f"--gpus all --cap-add SYS_ADMIN -p {shlex.quote(bind)}:{int(mon['dcgm_port'])}:9400 "
            f"{shlex.quote(DCGM_IMAGE)}"
        )
        node_cmd = (
            "docker rm -f dgx-node-exporter >/dev/null 2>&1 || true; "
            f"docker run -d --name dgx-node-exporter --restart unless-stopped "
            f"--pid host -p {shlex.quote(bind)}:{int(mon['node_exporter_port'])}:9100 "
            f"-v /:/host:ro,rslave {shlex.quote(NODE_IMAGE)} --path.rootfs=/host"
        )
        p1 = ex.command(dcgm_cmd, timeout=300)
        p2 = ex.command(node_cmd, timeout=300)
        ok = p1.returncode == 0 and p2.returncode == 0
        ok = ok and _wait_running(ex, "dgx-dcgm-exporter") and _wait_running(ex, "dgx-node-exporter")
        if ok:
            messages.append(f"{n.name}: exporters installed and verified")
        else:
            err = "\n".join(x for x in [_detail(p1), _detail(p2), _container_logs(ex, "dgx-dcgm-exporter"), _container_logs(ex, "dgx-node-exporter")] if x)
            messages.append(f"{n.name}: exporter error: {err[-1500:]}")
    return messages


def install_controller(nodes, cfg, secrets, controller):
    """Install/repair the controller-side Prometheus + Grafana stack.

    A failed image pull or container start raises instead of returning a
    success-like result. Callers must only record monitoring as installed after
    this function completes successfully.
    """
    mon = cfg["monitoring"]
    base = GENERATED_DIR / "monitoring"
    ds = base / "grafana" / "provisioning" / "datasources"
    dp = base / "grafana" / "provisioning" / "dashboards"
    dashboards = base / "grafana" / "dashboards"
    ds.mkdir(parents=True, exist_ok=True)
    dp.mkdir(parents=True, exist_ok=True)
    dashboards.mkdir(parents=True, exist_ok=True)

    dcgm_targets = [f"{n.management_ip}:{mon['dcgm_port']}" for n in nodes if n.management_ip]
    node_targets = [f"{n.management_ip}:{mon['node_exporter_port']}" for n in nodes if n.management_ip]

    prometheus = (
        "global:\n"
        "  scrape_interval: 15s\n"
        "  evaluation_interval: 15s\n"
        "scrape_configs:\n"
        "  - job_name: dcgm\n"
        "    static_configs:\n"
        f"      - targets: {json.dumps(dcgm_targets)}\n"
        "  - job_name: node\n"
        "    static_configs:\n"
        f"      - targets: {json.dumps(node_targets)}\n"
    )
    prometheus_file = base / "prometheus.yml"
    prometheus_file.write_text(prometheus, encoding="utf-8")

    (ds / "prometheus.yml").write_text(
        "apiVersion: 1\n"
        "datasources:\n"
        "  - name: Prometheus\n"
        "    type: prometheus\n"
        "    access: proxy\n"
        f"    url: http://127.0.0.1:{int(mon['prometheus_port'])}\n"
        "    isDefault: true\n",
        encoding="utf-8",
    )

    (dp / "dashboards.yml").write_text(
        "apiVersion: 1\n"
        "providers:\n"
        "  - name: DGX Spark\n"
        "    orgId: 1\n"
        "    folder: DGX Spark\n"
        "    type: file\n"
        "    disableDeletion: false\n"
        "    editable: true\n"
        "    options:\n"
        "      path: /var/lib/grafana/dashboards\n",
        encoding="utf-8",
    )

    try:
        r = requests.get(DCGM_DASHBOARD_URL, timeout=20)
        r.raise_for_status()
        (dashboards / "nvidia-dcgm.json").write_bytes(r.content)
    except Exception:
        # The metrics stack remains usable even if the optional dashboard JSON
        # cannot be fetched during installation.
        pass

    secrets.setdefault("grafana_admin_password", secret_token(16))
    save_secrets(secrets)

    ex = Executor(controller)

    # Pull both controller images *before* replacing any currently working
    # container. This is the important guard against stale/bad release pins.
    _pull(ex, PROM_IMAGE, "Prometheus")
    _pull(ex, GRAFANA_IMAGE, "Grafana")

    prom_run = (
        "docker rm -f dgx-prometheus >/dev/null 2>&1 || true; "
        f"docker run -d --name dgx-prometheus --restart unless-stopped "
        f"-p 127.0.0.1:{int(mon['prometheus_port'])}:9090 "
        f"-v {shlex.quote(str(prometheus_file))}:/etc/prometheus/prometheus.yml:ro "
        f"{shlex.quote(PROM_IMAGE)} --config.file=/etc/prometheus/prometheus.yml"
    )
    p = ex.command(prom_run, timeout=360)
    if p.returncode != 0 or not _wait_running(ex, "dgx-prometheus"):
        logs = _container_logs(ex, "dgx-prometheus")
        raise RuntimeError(f"Prometheus failed to start: {_detail(p)}\n{logs}".strip())

    grafana_run = (
        "docker rm -f dgx-grafana >/dev/null 2>&1 || true; "
        f"docker run -d --name dgx-grafana --restart unless-stopped --network host "
        f"-e GF_SERVER_HTTP_ADDR=127.0.0.1 "
        f"-e GF_SERVER_HTTP_PORT={int(mon['grafana_port'])} "
        f"-e GF_SECURITY_ADMIN_USER=admin "
        f"-e GF_SECURITY_ADMIN_PASSWORD={shlex.quote(secrets['grafana_admin_password'])} "
        f"-v {shlex.quote(str(base / 'grafana' / 'provisioning'))}:/etc/grafana/provisioning:ro "
        f"-v {shlex.quote(str(dashboards))}:/var/lib/grafana/dashboards:ro "
        f"-v dgx-grafana-data:/var/lib/grafana "
        f"{shlex.quote(GRAFANA_IMAGE)}"
    )
    p = ex.command(grafana_run, timeout=360)
    if p.returncode != 0 or not _wait_running(ex, "dgx-grafana"):
        logs = _container_logs(ex, "dgx-grafana")
        raise RuntimeError(f"Grafana failed to start: {_detail(p)}\n{logs}".strip())

    return [
        f"Prometheus installed and verified as {PROM_IMAGE}",
        f"Grafana installed and verified as {GRAFANA_IMAGE}",
    ]


def reconcile_monitoring(nodes, cfg, secrets, controller):
    """Recreate missing/stopped monitoring components from desired config."""
    messages = install_exporters(nodes, cfg)
    messages.extend(install_controller(nodes, cfg, secrets, controller))
    return messages


def stop_monitoring(nodes, controller):
    """Stop monitoring containers without failing when one is already absent."""
    out = []
    for n in nodes:
        ex = Executor(n)
        if n.local or ex.reachable():
            ex.command(
                "for c in dgx-dcgm-exporter dgx-node-exporter; do "
                "docker inspect \"$c\" >/dev/null 2>&1 && docker stop \"$c\" >/dev/null || true; done",
                timeout=120,
            )
            out.append(f"{n.name}: exporters stopped")
    ex = Executor(controller)
    ex.command(
        "for c in dgx-prometheus dgx-grafana; do "
        "docker inspect \"$c\" >/dev/null 2>&1 && docker stop \"$c\" >/dev/null || true; done",
        timeout=120,
    )
    out.append("controller: Prometheus/Grafana stopped")
    return out


def remove_monitoring(nodes, controller):
    out = []
    for n in nodes:
        ex = Executor(n)
        if n.local or ex.reachable():
            ex.command(
                "docker rm -f dgx-dcgm-exporter dgx-node-exporter >/dev/null 2>&1 || true",
                timeout=60,
            )
            out.append(f"{n.name}: exporters removed")
    Executor(controller).command(
        "docker rm -f dgx-prometheus dgx-grafana >/dev/null 2>&1 || true",
        timeout=60,
    )
    out.append("controller: Prometheus/Grafana removed; Grafana data volume retained")
    return out
