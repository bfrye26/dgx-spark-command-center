from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HOME = Path.home()
BASE = HOME / ".local" / "share" / "dgx-spark-command-center"
APP = BASE / "app"
NEXT = BASE / "app.next"
VENV = BASE / "venv"
CONFIG_DIR = HOME / ".config" / "dgx-spark-command-center"
DATA_DIR = BASE
SNAPSHOT_DIR = DATA_DIR / "upgrade-snapshots"
UNIT_DIR = HOME / ".config" / "systemd" / "user"
SERVICE_NAMES = ("dgx-spark-command-center.service", "dgx-spark-gateway.service")
CONTROL_DATA_FILES = (
    "state.json", "operations.db", "users.db", "jobs.db", "workbench.db", "workbench-media.db",
    "benchmarks.json", "runtime-pins.json", "resources.json", "workflows.db", "events.db", "migration-state.json",
)


def version_tuple(value: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(value or "0"))[:4]]
    return tuple((nums + [0, 0, 0, 0])[:4])


def installed_version() -> str:
    try:
        return (APP / "VERSION").read_text(encoding="utf-8").strip()
    except Exception:
        return "0.0.0"


def package_version(root: Path) -> str:
    try:
        return (root / "VERSION").read_text(encoding="utf-8").strip()
    except Exception as exc:
        raise RuntimeError(f"Package VERSION is missing or unreadable: {exc}")


def _config() -> dict:
    path = CONFIG_DIR / "config.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _target_python(root: Path) -> list[str]:
    py = VENV / "bin" / "python"
    return [str(py if py.exists() else Path(sys.executable))]


def _run(cmd: list[str], *, timeout: int = 1800, check: bool = True, env: dict | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, env=env, cwd=cwd)
    if check and p.returncode != 0:
        detail = (p.stderr or p.stdout or "").strip()[-5000:]
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{detail}")
    return p


def _migration_plan(root: Path, old: str, new: str, *, repair: bool = False) -> list[dict]:
    env = dict(os.environ)
    env["DGXCC_ROOT"] = str(root)
    env["PYTHONPATH"] = str(root)
    p = _run(
        [sys.executable, "-m", "command_center.migrations", "plan", "--from", old, "--to", new, "--json"] + (["--repair"] if repair else []),
        timeout=60, env=env, cwd=root,
    )
    return json.loads(p.stdout or "[]")


def plan_upgrade(root: Path, *, controller_only: bool = False, repair: bool = False, allow_downgrade: bool = False) -> dict:
    root = root.resolve()
    target = package_version(root)
    current = installed_version()
    if APP.exists() and version_tuple(target) < version_tuple(current) and not allow_downgrade:
        raise RuntimeError(f"Refusing downgrade from {current} to {target}. Use --allow-downgrade only when you intend to roll back compatibility manually.")
    if APP.exists() and version_tuple(target) == version_tuple(current) and not repair:
        status = "same-version"
    elif not APP.exists():
        status = "fresh-install"
    else:
        status = "upgrade"
    cfg = _config()
    nodes = cfg.get("cluster", {}).get("nodes", []) if isinstance(cfg, dict) else []
    workers = [n for n in nodes if not n.get("local") and n.get("role") != "controller"]
    migrations = _migration_plan(root, current, target, repair=repair) if APP.exists() else []
    if status == "same-version":
        actions = ["No changes required; the installed release already matches this package"]
    elif status == "fresh-install":
        actions = ["Use ./install.sh for the first Command Center installation"]
    else:
        actions = [
            "Validate target package and free disk space",
            "Create a rollback snapshot of application, configuration and control-plane databases",
            "Install/verify Python dependencies",
            "Apply version-ordered migrations" if migrations else "No version migration is required",
            "Reconcile infrastructure requested by migrations/repair mode",
            "Restart and health-check controller services",
        ]
        if workers and not controller_only:
            actions += [f"Update {len(workers)} worker Spark(s) transactionally", "Verify every worker reports the target version"]
    return {
        "installed_version": current if APP.exists() else None,
        "package_version": target,
        "status": status,
        "cluster_nodes": len(nodes) or (1 if APP.exists() else 0),
        "workers": len(workers),
        "controller_only": bool(controller_only),
        "repair": bool(repair),
        "migrations": migrations,
        "actions": actions,
        "models_and_workloads": "preserved",
    }


def _free_kb(path: Path) -> int:
    usage = shutil.disk_usage(path if path.exists() else HOME)
    return int(usage.free // 1024)


def preflight(root: Path, plan: dict) -> list[str]:
    required = [root / "VERSION", root / "install.sh", root / "requirements.txt", root / "command_center", root / "dgx-spark", root / "upgrade"]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise RuntimeError("Upgrade package is incomplete: " + ", ".join(missing))
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is required")
    if _free_kb(HOME) < 5 * 1024 * 1024:
        raise RuntimeError("At least 5 GB of free home-directory storage is required before upgrade")
    compile_result = _run([sys.executable, "-m", "compileall", "-q", str(root / "command_center")], timeout=120, check=False)
    if compile_result.returncode != 0:
        raise RuntimeError("Target package failed Python validation: " + (compile_result.stderr or compile_result.stdout)[-3000:])
    notes = [f"Python {sys.version.split()[0]}", f"Free space: {shutil.disk_usage(HOME).free // (1024**3)} GB", "Target package syntax validated"]
    for command in ("docker", "nvidia-smi", "systemctl", "ssh"):
        if shutil.which(command):
            notes.append(f"{command}: available")
        else:
            raise RuntimeError(f"Required command not found: {command}")
    docker = _run(["docker", "info"], timeout=30, check=False)
    if docker.returncode != 0:
        raise RuntimeError("Docker is not usable by this user")
    gpu = _run(["nvidia-smi", "-L"], timeout=30, check=False)
    if gpu.returncode != 0:
        raise RuntimeError("NVIDIA GPU/driver is not available")
    return notes


def _sqlite_snapshot(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(source)
    try:
        dst = sqlite3.connect(destination)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def create_snapshot(current_version: str) -> Path:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snap = SNAPSHOT_DIR / f"{stamp}-{current_version}"
    snap.mkdir(parents=True, exist_ok=False)
    if APP.exists():
        shutil.copytree(APP, snap / "app", symlinks=True)
    if CONFIG_DIR.exists():
        shutil.copytree(CONFIG_DIR, snap / "config", symlinks=True)
    data = snap / "data"
    data.mkdir()
    for name in CONTROL_DATA_FILES:
        src = DATA_DIR / name
        if not src.exists():
            continue
        dst = data / name
        if src.suffix == ".db":
            _sqlite_snapshot(src, dst)
        else:
            shutil.copy2(src, dst)
    units = snap / "systemd"
    units.mkdir()
    for service in SERVICE_NAMES:
        src = UNIT_DIR / service
        if src.exists():
            shutil.copy2(src, units / service)
    freeze = snap / "pip-freeze.txt"
    if (VENV / "bin" / "pip").exists():
        p = _run([str(VENV / "bin" / "pip"), "freeze"], timeout=120, check=False)
        freeze.write_text(p.stdout or "", encoding="utf-8")
    (snap / "snapshot.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": current_version,
        "status": "prepared",
    }, indent=2), encoding="utf-8")
    return snap


def _snapshot_manifest(snap: Path) -> dict:
    try:
        return json.loads((snap / "snapshot.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _set_snapshot_status(snap: Path, status: str, **extra) -> None:
    data = _snapshot_manifest(snap)
    data.update(extra)
    data["status"] = status
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    (snap / "snapshot.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def list_snapshots() -> list[Path]:
    if not SNAPSHOT_DIR.exists():
        return []
    return sorted([p for p in SNAPSHOT_DIR.iterdir() if p.is_dir() and (p / "snapshot.json").exists()], reverse=True)


def _restore_data(snap: Path) -> None:
    saved_cfg = snap / "config"
    if saved_cfg.exists():
        shutil.rmtree(CONFIG_DIR, ignore_errors=True)
        shutil.copytree(saved_cfg, CONFIG_DIR, symlinks=True)
    data = snap / "data"
    if data.exists():
        saved_names = {p.name for p in data.iterdir()}
        for name in CONTROL_DATA_FILES:
            dst = DATA_DIR / name
            if name not in saved_names and dst.exists():
                if dst.is_dir(): shutil.rmtree(dst)
                else: dst.unlink()
        for src in data.iterdir():
            dst = DATA_DIR / src.name
            if dst.exists():
                if dst.is_dir(): shutil.rmtree(dst)
                else: dst.unlink()
            shutil.copy2(src, dst)
    units = snap / "systemd"
    if units.exists():
        UNIT_DIR.mkdir(parents=True, exist_ok=True)
        for src in units.iterdir():
            shutil.copy2(src, UNIT_DIR / src.name)


def restart_services() -> None:
    _run(["systemctl", "--user", "daemon-reload"], timeout=60, check=False)
    for service in SERVICE_NAMES:
        p = _run(["systemctl", "--user", "is-enabled", service], timeout=30, check=False)
        if p.returncode == 0:
            _run(["systemctl", "--user", "restart", service], timeout=120, check=False)


def restore_snapshot(snap: Path, *, restart: bool = True) -> dict:
    snap = snap.resolve()
    if not (snap / "app" / "VERSION").exists():
        raise RuntimeError(f"Snapshot does not contain a restorable application: {snap}")
    shutil.rmtree(NEXT, ignore_errors=True)
    failed = BASE / "app.failed"
    shutil.rmtree(failed, ignore_errors=True)
    if APP.exists():
        APP.rename(failed)
    shutil.copytree(snap / "app", APP, symlinks=True)
    _restore_data(snap)
    os.chmod(APP / "install.sh", 0o755)
    _run([str(APP / "install.sh"), "--noninteractive"], timeout=1800)
    if restart:
        restart_services()
    shutil.rmtree(failed, ignore_errors=True)
    _set_snapshot_status(snap, "rolled-back", restored_at=datetime.now(timezone.utc).isoformat())
    return {"restored_version": (APP / "VERSION").read_text().strip(), "snapshot": str(snap)}


def latest_snapshot() -> Path:
    rows = list_snapshots()
    if not rows:
        raise RuntimeError("No upgrade rollback snapshot is available")
    return rows[0]


def _stage_package(root: Path) -> None:
    shutil.rmtree(NEXT, ignore_errors=True)
    shutil.copytree(root, NEXT, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    for name in ("install.sh", "install-worker.sh", "uninstall.sh", "dgx-spark", "pair-node.sh", "upgrade"):
        path = NEXT / name
        if path.exists():
            os.chmod(path, 0o755)


def _activate_staged() -> None:
    old = BASE / "app.pre-upgrade"
    shutil.rmtree(old, ignore_errors=True)
    if APP.exists(): APP.rename(old)
    NEXT.rename(APP)
    shutil.rmtree(old, ignore_errors=True)


def _run_target_module(args: list[str], *, timeout: int = 1800) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["DGXCC_ROOT"] = str(APP)
    env["PYTHONPATH"] = str(APP)
    py = VENV / "bin" / "python"
    return _run([str(py), "-m"] + args, timeout=timeout, env=env, cwd=APP)


def _run_migrations(old: str, new: str, *, repair: bool = False) -> list[dict]:
    args = ["command_center.migrations", "run", "--from", old, "--to", new, "--json"]
    if repair: args.append("--repair")
    p = _run_target_module(args, timeout=1800)
    return json.loads(p.stdout or "[]")


def _update_workers_transactional() -> dict:
    code = r'''
import json, sys
from command_center.workers import update_all_transactional
try:
    rows = update_all_transactional(finalize=False, verbose=True)
    print("DGXCC_WORKER_RESULT=" + json.dumps([{"node": n.name, "version": s.version if s else None, "error": e} for n,s,e in rows]))
except Exception as exc:
    print("DGXCC_WORKER_ERROR=" + str(exc), file=sys.stderr)
    raise
'''
    env = dict(os.environ); env["DGXCC_ROOT"] = str(APP); env["PYTHONPATH"] = str(APP)
    p = _run([str(VENV / "bin" / "python"), "-c", code], timeout=3600, env=env, cwd=APP)
    marker = next((line.split("=",1)[1] for line in p.stdout.splitlines() if line.startswith("DGXCC_WORKER_RESULT=")), "[]")
    return {"results": json.loads(marker), "log": p.stdout}


def _worker_action(name: str) -> None:
    code = f"from command_center.workers import {name}; {name}()"
    env = dict(os.environ); env["DGXCC_ROOT"] = str(APP); env["PYTHONPATH"] = str(APP)
    _run([str(VENV / "bin" / "python"), "-c", code], timeout=1800, env=env, cwd=APP, check=False)


def _doctor() -> str:
    p = _run_target_module(["command_center", "doctor"], timeout=180)
    return p.stdout


def _prune_snapshots(keep: int) -> None:
    for old in list_snapshots()[max(1, int(keep)):]:
        shutil.rmtree(old, ignore_errors=True)


def schedule_service_restart(delay: int = 4) -> None:
    subprocess.Popen(
        ["bash", "-lc", f"sleep {max(1, int(delay))}; systemctl --user daemon-reload >/dev/null 2>&1 || true; systemctl --user try-restart dgx-spark-command-center.service dgx-spark-gateway.service >/dev/null 2>&1 || true"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )


def run_upgrade(root: Path, *, controller_only: bool = False, repair: bool = False, allow_downgrade: bool = False, skip_preflight: bool = False, defer_service_restart: bool = False) -> dict:
    root = root.resolve()
    plan = plan_upgrade(root, controller_only=controller_only, repair=repair, allow_downgrade=allow_downgrade)
    if plan["status"] == "fresh-install":
        raise RuntimeError("No existing Command Center installation was found. Use ./install.sh for the first installation.")
    if plan["status"] == "same-version" and not repair:
        return {"status": "already-current", "plan": plan}
    if not skip_preflight:
        preflight(root, plan)
    current = plan["installed_version"] or "0.0.0"
    target = plan["package_version"]
    snapshot = create_snapshot(current)
    workers_updated = False
    try:
        _stage_package(root)
        _activate_staged()
        _run([str(APP / "install.sh"), "--noninteractive"], timeout=1800)
        migrations = _run_migrations(current, target, repair=repair)
        if not defer_service_restart:
            restart_services()
            time.sleep(1)
        doctor_before_workers = _doctor()
        worker_result = {"results": []}
        if plan["workers"] and not controller_only:
            worker_result = _update_workers_transactional()
            workers_updated = True
        doctor_final = _doctor()
        actual = installed_version()
        if actual != target:
            raise RuntimeError(f"Controller version verification failed: expected {target}, got {actual}")
        if workers_updated:
            _worker_action("finalize_pending_updates")
        _set_snapshot_status(snapshot, "completed", upgraded_to=target, completed_at=datetime.now(timezone.utc).isoformat())
        if defer_service_restart:
            schedule_service_restart()
        keep = int(_config().get("upgrades", {}).get("keep_snapshots", 3) or 3)
        _prune_snapshots(keep)
        return {
            "status": "upgraded" if not repair else "repaired",
            "from_version": current,
            "version": target,
            "snapshot": str(snapshot),
            "migrations": migrations,
            "workers": worker_result.get("results", []),
            "doctor": doctor_final or doctor_before_workers,
        }
    except Exception as exc:
        if workers_updated:
            _worker_action("rollback_pending_updates")
        try:
            restore_snapshot(snapshot, restart=not defer_service_restart)
            if defer_service_restart:
                schedule_service_restart()
        except Exception as rollback_exc:
            _set_snapshot_status(snapshot, "rollback-failed", error=str(exc), rollback_error=str(rollback_exc))
            raise RuntimeError(f"Upgrade failed: {exc}. Automatic rollback ALSO failed: {rollback_exc}") from exc
        _set_snapshot_status(snapshot, "auto-rolled-back", error=str(exc))
        raise RuntimeError(f"Upgrade failed and the previous version was restored: {exc}") from exc


def repair_current(root: Path) -> dict:
    return run_upgrade(root, controller_only=False, repair=True, allow_downgrade=False)
