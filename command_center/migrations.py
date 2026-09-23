from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .paths import DATA_DIR

MIGRATION_STATE = DATA_DIR / "migration-state.json"


def version_tuple(value: str) -> tuple[int, ...]:
    """Return a comparison-safe tuple for normal Command Center semver values."""
    nums = [int(x) for x in re.findall(r"\d+", str(value or "0"))[:4]]
    return tuple((nums + [0, 0, 0, 0])[:4])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_state() -> dict:
    try:
        data = json.loads(MIGRATION_STATE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(state: dict) -> None:
    MIGRATION_STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = MIGRATION_STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(MIGRATION_STATE)


def _normalize_config() -> list[str]:
    from .config import load_config, save_config
    cfg = load_config()
    save_config(cfg)
    return ["Normalized Command Center configuration to the current schema."]


def _upgrade_framework_config() -> list[str]:
    from .config import load_config, save_config
    cfg = load_config()
    upgrades = cfg.setdefault("upgrades", {})
    upgrades.setdefault("keep_snapshots", 3)
    upgrades.setdefault("reconcile_infrastructure", True)
    upgrades.setdefault("update_workers", True)
    save_config(cfg)
    return ["Enabled V5.2 transactional upgrade defaults and rollback snapshot retention."]


def _reconcile_monitoring_if_enabled() -> list[str]:
    from .config import load_config, load_secrets
    from .executor import Node
    from .monitoring import reconcile_monitoring

    cfg = load_config()
    if not cfg.get("monitoring", {}).get("enabled"):
        return ["Monitoring is disabled; no monitoring migration was required."]
    user = cfg.get("cluster", {}).get("ssh_user", "")
    nodes = [Node.from_dict(n, user) for n in cfg.get("cluster", {}).get("nodes", [])]
    if not nodes:
        return ["Monitoring is enabled but no cluster nodes are configured; reconciliation deferred."]
    controller_name = cfg.get("cluster", {}).get("controller")
    controller = next((n for n in nodes if n.name == controller_name), nodes[0])
    return reconcile_monitoring(nodes, cfg, load_secrets(), controller)


MIGRATIONS: list[dict] = [
    {
        "id": "5.0.0-normalize-config",
        "version": "5.0.0",
        "description": "Normalize legacy controller configuration before V5 features are used.",
        "action": _normalize_config,
    },
    {
        "id": "5.1.1-monitoring-reconcile",
        "version": "5.1.1",
        "description": "Reconcile the corrected Grafana/Prometheus monitoring stack when monitoring is enabled.",
        "action": _reconcile_monitoring_if_enabled,
    },
    {
        "id": "5.2.0-upgrade-framework",
        "version": "5.2.0",
        "description": "Persist transactional upgrade, snapshot-retention and infrastructure-reconciliation defaults.",
        "action": _upgrade_framework_config,
    },
]


def plan_migrations(from_version: str, to_version: str, *, repair: bool = False) -> list[dict]:
    old = version_tuple(from_version)
    new = version_tuple(to_version)
    rows = []
    for migration in MIGRATIONS:
        mv = version_tuple(migration["version"])
        if repair:
            selected = mv <= new
        else:
            selected = old < mv <= new
        if selected:
            rows.append({k: v for k, v in migration.items() if k != "action"})
    return rows


def run_migrations(from_version: str, to_version: str, *, repair: bool = False, force: bool = False) -> list[dict]:
    state = _load_state()
    applied = state.setdefault("applied", {})
    wanted = {row["id"] for row in plan_migrations(from_version, to_version, repair=repair)}
    results = []
    for migration in MIGRATIONS:
        if migration["id"] not in wanted:
            continue
        if migration["id"] in applied and not (repair or force):
            results.append({"id": migration["id"], "status": "already-applied", "messages": []})
            continue
        messages = migration["action"]() or []
        applied[migration["id"]] = {
            "version": migration["version"],
            "applied_at": _now(),
            "from_version": from_version,
            "to_version": to_version,
        }
        _save_state(state)
        results.append({"id": migration["id"], "status": "applied", "messages": messages})
    state["last_run"] = {"from_version": from_version, "to_version": to_version, "at": _now(), "repair": bool(repair)}
    _save_state(state)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m command_center.migrations")
    sub = ap.add_subparsers(dest="action", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--from", dest="from_version", required=True)
        p.add_argument("--to", dest="to_version", required=True)
        p.add_argument("--repair", action="store_true")
        p.add_argument("--json", action="store_true")
        if name == "run":
            p.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.action == "plan":
        result = plan_migrations(args.from_version, args.to_version, repair=args.repair)
    else:
        result = run_migrations(args.from_version, args.to_version, repair=args.repair, force=args.force)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for row in result:
            print(f"{row['id']}: {row.get('status', row.get('description', ''))}")


if __name__ == "__main__":
    main()
