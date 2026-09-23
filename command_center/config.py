from __future__ import annotations
import os
import socket
from pathlib import Path
from typing import Any
from .paths import CONFIG_FILE, SECRETS_FILE, LEGACY_CONFIG, ensure_dirs
from .util import atomic_json, load_json, secret_token

DEFAULT_CONFIG = {
    "schema": 4,
    "cluster": {
        "name": "DGX Spark Cluster",
        "spark_count": 1,
        "topology": "single",
        "controller": socket.gethostname(),
        "ssh_user": os.environ.get("USER", ""),
        "ssh_identity": str(Path.home() / ".ssh" / "dgxcc_ed25519"),
        "nodes": [],
    },
    "web": {
        "host": "127.0.0.1",
        "port": 8787,
        "require_auth": True,
        "tls_cert": "",
        "tls_key": "",
        "allow_insecure_lan": False,
    },
    "gateway": {
        "host": "127.0.0.1",
        "port": 8788,
        "enabled": True,
        "tls_cert": "",
        "tls_key": "",
        "allow_insecure_lan": False,
    },
    "monitoring": {
        "enabled": False,
        "prometheus_port": 9090,
        "grafana_port": 3000,
        "dcgm_port": 9400,
        "node_exporter_port": 9100,
    },
    "preferences": {
        "default_interface": "api",
        "allow_experimental": False,
        "keep_models_on_uninstall": True,
    },
    "updates": {
        "feed_url": "",
        "auto_update_workers": True,
    },
    "upgrades": {
        "keep_snapshots": 3,
        "reconcile_infrastructure": True,
        "update_workers": True,
    },
    "jobs": {
        "auto_prepare": False,
        "max_parallel_per_node": 1,
    },
    "scheduler": {
        "prefer_cached_models": True,
        "replicate_when_wait_seconds": 600,
        "enforce_reservations": True,
    },
    "workflows": {
        "enabled": True,
        "max_steps": 100,
        "schedules_enabled": True,
        "webhooks_enabled": True,
    },
    "notifications": {
        "enabled": True,
        "retention_days": 30,
    },
    "recovery": {
        "enabled": True,
        "scan_interval_seconds": 30,
        "repair_after_failures": 3,
    },
    "auth": {
        "session_hours": 12,
        "default_job_quota": 20,
    },
    "legacy": {"imported": False, "config_path": str(LEGACY_CONFIG)},
}

def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for key, value in b.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out



_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

def _section_has_tls(section: dict[str, Any]) -> bool:
    return bool(section.get("tls_cert") and section.get("tls_key"))

def normalize_network_bindings(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """
    Safely migrate stale dashboard/gateway bind settings.

    Early V4 development builds could persist ``0.0.0.0`` (or another LAN
    address) without TLS. Newer releases intentionally refuse that binding.
    On upgrade, coerce only those *unapproved insecure* bindings back to
    loopback so the controller can start and be reached through the documented
    SSH/NVIDIA Sync tunnel. Explicit TLS or allow_insecure_lan settings are
    preserved.
    """
    changed: list[str] = []
    for name in ("web", "gateway"):
        section = cfg.setdefault(name, {})
        host = str(section.get("host") or "127.0.0.1").strip()
        section["host"] = host
        if (
            host not in _LOOPBACK_HOSTS
            and not _section_has_tls(section)
            and not bool(section.get("allow_insecure_lan"))
        ):
            section["host"] = "127.0.0.1"
            changed.append(name)
    return cfg, changed

def load_config() -> dict[str, Any]:
    ensure_dirs()
    cfg = _deep_merge(DEFAULT_CONFIG, load_json(CONFIG_FILE, {}))
    cfg["schema"] = DEFAULT_CONFIG["schema"]
    cfg, _ = normalize_network_bindings(cfg)
    return cfg

def save_config(cfg: dict[str, Any]) -> None:
    ensure_dirs()
    atomic_json(CONFIG_FILE, cfg)

def load_secrets() -> dict[str, Any]:
    ensure_dirs()
    sec = load_json(SECRETS_FILE, {})
    if not isinstance(sec, dict):
        sec = {}
    changed = False
    if "dashboard_token" not in sec:
        sec["dashboard_token"] = secret_token()
        changed = True

    # One-time migration from v1/v2. Import an existing API key before
    # generating a new one so OpenCode/other clients keep working after an
    # upgrade. Fresh installs always receive a gateway key and fail closed.
    if LEGACY_CONFIG.exists() and (not sec.get("vllm_api_key") or (not sec.get("hf_token") and not sec.get("hf_token_legacy_migrated"))):
        try:
            values = {}
            for line in LEGACY_CONFIG.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "=" not in line or line.lstrip().startswith("#"):
                    continue
                key, raw = line.split("=", 1)
                raw = raw.strip().strip('"').strip("'").replace("\\ ", " ")
                values[key.strip()] = raw
            if values.get("VLLM_API_KEY") and not sec.get("vllm_api_key"):
                sec["vllm_api_key"] = values["VLLM_API_KEY"]
                changed = True
            if not sec.get("hf_token_legacy_migrated"):
                if values.get("HF_TOKEN") and not sec.get("hf_token"):
                    sec["hf_token"] = values["HF_TOKEN"]
                sec["hf_token_legacy_migrated"] = True
                changed = True
        except Exception:
            pass

    if not sec.get("vllm_api_key"):
        sec["vllm_api_key"] = secret_token(32)
        changed = True
    if changed:
        atomic_json(SECRETS_FILE, sec)
    return sec

def save_secrets(sec: dict[str, Any]) -> None:
    atomic_json(SECRETS_FILE, sec)

def import_legacy_config(cfg: dict[str, Any]):
    if not LEGACY_CONFIG.exists():
        return cfg, {}
    values = {}
    for line in LEGACY_CONFIG.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        key, raw = line.split("=", 1)
        raw = raw.strip()
        if raw.startswith("'") and raw.endswith("'"):
            raw = raw[1:-1]
        elif raw.startswith('"') and raw.endswith('"'):
            raw = raw[1:-1]
        values[key.strip()] = raw.replace("\\ ", " ")
    cfg["legacy"]["imported"] = True
    return cfg, values
