from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import load_config
from .executor import Node, Executor
from .paths import ROOT
from .registry import Registry

PAIR_KEY = Path.home() / ".ssh" / "dgxcc_ed25519"
REMOTE_BASE = "$HOME/.local/share/dgx-spark-command-center"
REMOTE_APP = f"{REMOTE_BASE}/app"
REMOTE_CLI = "$HOME/.local/bin/dgx-spark"


@dataclass
class WorkerStatus:
    node: str
    reachable: bool = False
    installed: bool = False
    version: str = ""
    python: bool = False
    docker: bool = False
    docker_access: bool = False
    nvidia: bool = False
    worker_state: dict | None = None
    error: str = ""

    def as_dict(self):
        return {
            "node": self.node,
            "reachable": self.reachable,
            "installed": self.installed,
            "version": self.version,
            "python": self.python,
            "docker": self.docker,
            "docker_access": self.docker_access,
            "nvidia": self.nvidia,
            "worker_state": self.worker_state or {},
            "error": self.error,
        }


def configured_nodes(cfg=None):
    cfg = cfg or load_config()
    default_user = cfg["cluster"].get("ssh_user", "")
    return [Node.from_dict(n, default_user) for n in cfg["cluster"].get("nodes", [])]


def worker_nodes(cfg=None):
    return [n for n in configured_nodes(cfg) if not n.local and n.role != "controller"]


def probe_worker(node: Node) -> WorkerStatus:
    status = WorkerStatus(node=node.name)
    ex = Executor(node)
    try:
        status.reachable = ex.reachable()
        if not status.reachable:
            status.error = "SSH is not reachable"
            return status

        def ok(command: str) -> bool:
            return ex.command(command, timeout=15).returncode == 0

        status.python = ok("command -v python3 >/dev/null 2>&1")
        status.docker = ok("command -v docker >/dev/null 2>&1")
        status.docker_access = ok("docker info >/dev/null 2>&1") if status.docker else False
        status.nvidia = ok("nvidia-smi -L >/dev/null 2>&1")

        p = ex.command(
            'cat "$HOME/.local/share/dgx-spark-command-center/app/VERSION" 2>/dev/null || true',
            timeout=10,
        )
        status.version = p.stdout.strip()
        status.installed = bool(status.version)

        p = ex.command(
            'cat "$HOME/.config/dgx-spark-command-center/worker.json" 2>/dev/null || true',
            timeout=10,
        )
        if p.stdout.strip():
            try:
                status.worker_state = json.loads(p.stdout)
            except Exception:
                status.worker_state = {}
        return status
    except Exception as exc:
        status.error = str(exc)
        return status


def _ssh_base(node: Node):
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=8",
        "-o", "StrictHostKeyChecking=accept-new",
    ]
    if PAIR_KEY.exists():
        cmd += ["-i", str(PAIR_KEY), "-o", "IdentitiesOnly=yes"]
    cmd.append(f"{node.ssh_user}@{node.management_ip}")
    return cmd


def _scp_base():
    cmd = [
        "scp",
        "-q",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=8",
        "-o", "StrictHostKeyChecking=accept-new",
    ]
    if PAIR_KEY.exists():
        cmd += ["-i", str(PAIR_KEY), "-o", "IdentitiesOnly=yes"]
    return cmd


def _make_app_archive() -> Path:
    fd, name = tempfile.mkstemp(prefix="dgxcc-app-", suffix=".tar.gz")
    os.close(fd)
    path = Path(name)
    skip_parts = {"__pycache__", ".git"}

    def filt(info: tarfile.TarInfo):
        parts = Path(info.name).parts
        if any(part in skip_parts for part in parts):
            return None
        if info.name.endswith(".pyc"):
            return None
        return info

    with tarfile.open(path, "w:gz") as tar:
        for child in ROOT.iterdir():
            if child.name in skip_parts:
                continue
            tar.add(child, arcname=child.name, recursive=True, filter=filt)
    return path


def sync_app(node: Node) -> None:
    if not node.management_ip:
        raise RuntimeError(f"{node.name} has no management IP")
    archive = _make_app_archive()
    remote_archive = f"/tmp/dgxcc-{__version__}.tar.gz"
    try:
        scp = _scp_base() + [str(archive), f"{node.ssh_user}@{node.management_ip}:{remote_archive}"]
        p = subprocess.run(scp, text=True, capture_output=True, timeout=180)
        if p.returncode != 0:
            raise RuntimeError(f"Copy failed: {(p.stderr or p.stdout).strip()}")

        remote = f'''set -euo pipefail
BASE="$HOME/.local/share/dgx-spark-command-center"
NEXT="$BASE/app.next"
CURRENT="$BASE/app"
PREV="$BASE/app.previous"
rm -rf "$NEXT"
mkdir -p "$NEXT"
tar -xzf {remote_archive} -C "$NEXT"
rm -f {remote_archive}
chmod +x "$NEXT/install-worker.sh" "$NEXT/dgx-spark" "$NEXT/pair-node.sh" 2>/dev/null || true
rm -rf "$PREV"
if [ -d "$CURRENT" ]; then mv "$CURRENT" "$PREV"; fi
mv "$NEXT" "$CURRENT"
if ! "$CURRENT/install-worker.sh" --noninteractive; then
  echo "Worker install failed; restoring previous application" >&2
  rm -rf "$CURRENT"
  if [ -d "$PREV" ]; then mv "$PREV" "$CURRENT"; fi
  exit 1
fi
'''
        cmd = _ssh_base(node) + ["bash -lc " + shlex.quote(remote)]
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=1800)
        if p.returncode != 0:
            raise RuntimeError((p.stderr or p.stdout).strip())
    finally:
        archive.unlink(missing_ok=True)


def bootstrap_worker(node: Node, *, force: bool = False) -> WorkerStatus:
    before = probe_worker(node)
    if not before.reachable:
        raise RuntimeError(f"{node.name}: passwordless SSH is not ready")

    if before.installed and before.version == __version__ and not force:
        return before

    sync_app(node)
    after = probe_worker(node)
    if not after.installed:
        raise RuntimeError(f"{node.name}: worker runtime did not install correctly")
    if after.version != __version__:
        raise RuntimeError(f"{node.name}: worker version verification failed (expected {__version__}, got {after.version or 'unknown'})")

    reg = Registry()
    reg.state.setdefault("workers", {})[node.name] = {
        "management_ip": node.management_ip,
        "version": after.version,
        "managed": True,
        "last_bootstrap": datetime.now(timezone.utc).isoformat(),
    }
    reg.event("worker_bootstrap", {"node": node.name, "version": after.version})
    reg.save()
    return after


def bootstrap_all(*, force: bool = False, verbose: bool = True):
    cfg = load_config()
    workers = worker_nodes(cfg)
    results = []
    if not workers:
        if verbose:
            print("No worker Sparks are configured.")
        return results

    for node in workers:
        if verbose:
            print(f"\n{node.name}: checking worker runtime...")
        try:
            before = probe_worker(node)
            if verbose:
                if before.installed:
                    print(f"  current version: {before.version or 'unknown'}")
                else:
                    print("  Command Center worker: not installed")
            after = bootstrap_worker(node, force=force)
            results.append((node, after, None))
            if verbose:
                print(f"  READY: Command Center worker {after.version}")
                print(f"  Docker: {'OK' if after.docker_access else 'needs attention'}")
                print(f"  NVIDIA: {'OK' if after.nvidia else 'needs attention'}")
        except Exception as exc:
            results.append((node, None, str(exc)))
            if verbose:
                print(f"  FAILED: {exc}")
    return results


def update_all():
    return bootstrap_all(force=True, verbose=True)


def rollback_pending_updates():
    """Roll back every worker that still retains an app.previous directory."""
    errors = []
    for node in worker_nodes():
        try:
            rollback_worker_update(node)
        except Exception as exc:
            errors.append(f"{node.name}: {exc}")
    if errors:
        raise RuntimeError("Worker rollback errors: " + "; ".join(errors))


def finalize_pending_updates():
    """Remove retained pre-update applications after the cluster is verified."""
    errors = []
    for node in worker_nodes():
        try:
            finalize_worker_update(node)
        except Exception as exc:
            errors.append(f"{node.name}: {exc}")
    if errors:
        raise RuntimeError("Worker finalize errors: " + "; ".join(errors))


def update_all_transactional(*, finalize: bool = True, verbose: bool = True):
    """Update workers in sequence and roll back successful peers if one fails."""
    rows = bootstrap_all(force=True, verbose=verbose)
    failures = [err for _, _, err in rows if err]
    if failures:
        rollback_errors = []
        for node, status, err in rows:
            if err or status is None:
                continue
            try:
                rollback_worker_update(node)
            except Exception as exc:
                rollback_errors.append(f"{node.name}: {exc}")
        detail = "; ".join(failures + rollback_errors)
        raise RuntimeError("Worker update failed; updated workers were rolled back: " + detail)
    if finalize:
        finalize_pending_updates()
    return rows


def rollback_worker_update(node: Node):
    """Swap a worker back to its retained pre-update application."""
    remote = r'''set -euo pipefail
BASE="$HOME/.local/share/dgx-spark-command-center"
CURRENT="$BASE/app"
PREV="$BASE/app.previous"
FAILED="$BASE/app.failed"
[ -d "$PREV" ] || exit 0
rm -rf "$FAILED"
if [ -d "$CURRENT" ]; then mv "$CURRENT" "$FAILED"; fi
mv "$PREV" "$CURRENT"
"$CURRENT/install-worker.sh" --noninteractive
rm -rf "$FAILED"
'''
    p = Executor(node).command(remote, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: worker rollback failed: {(p.stderr or p.stdout)[-2000:]}")


def finalize_worker_update(node: Node):
    p = Executor(node).command(
        'rm -rf "$HOME/.local/share/dgx-spark-command-center/app.previous"',
        timeout=120,
    )
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: could not finalize worker update")


def worker_status_table():
    cfg = load_config()
    workers = worker_nodes(cfg)
    if not workers:
        print("No worker Sparks are configured.")
        return []

    statuses = []
    print("\nManaged worker Sparks")
    print("=" * 92)
    print(f"{'Node':<22} {'SSH':<7} {'Worker':<12} {'Version':<10} {'Docker':<9} {'NVIDIA':<8}")
    print("-" * 92)
    for node in workers:
        st = probe_worker(node)
        statuses.append(st)
        print(
            f"{node.name:<22} "
            f"{('READY' if st.reachable else 'FAIL'):<7} "
            f"{('CURRENT' if st.version == __version__ else 'OUTDATED' if st.installed else 'MISSING'):<12} "
            f"{(st.version or '-'):<10} "
            f"{('OK' if st.docker_access else 'FAIL'):<9} "
            f"{('OK' if st.nvidia else 'FAIL'):<8}"
        )
        if st.error:
            print(f"  {st.error}")
    print()
    return statuses


def uninstall_worker(node: Node, *, keep_workloads: bool = True):
    ex = Executor(node)
    if not ex.reachable():
        raise RuntimeError(f"{node.name}: SSH is not reachable")
    # Worker software only. Models and AI workload containers are intentionally
    # retained unless the user removes those workloads separately.
    cmd = r'''set -e
systemctl --user disable --now dgx-spark-command-center.service >/dev/null 2>&1 || true
systemctl --user disable --now dgx-spark-worker.service >/dev/null 2>&1 || true
rm -f "$HOME/.config/systemd/user/dgx-spark-command-center.service"
rm -f "$HOME/.config/systemd/user/dgx-spark-worker.service"
systemctl --user daemon-reload >/dev/null 2>&1 || true
rm -f "$HOME/.local/bin/dgx-spark"
rm -rf "$HOME/.local/share/dgx-spark-command-center/app"
rm -rf "$HOME/.local/share/dgx-spark-command-center/venv"
rm -f "$HOME/.config/dgx-spark-command-center/worker.json"
'''
    p = ex.command(cmd, timeout=120)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())
    reg = Registry()
    reg.state.setdefault("workers", {}).pop(node.name, None)
    reg.event("worker_uninstall", {"node": node.name, "kept_workloads": keep_workloads})
    reg.save()


def remote_dgx(node: Node, args: str, timeout: int = 3600):
    ex = Executor(node)
    command = (
        'export PATH="$HOME/.local/bin:$PATH"; '
        'export DGXCC_WORKER_CALL=1; '
        f'"$HOME/.local/bin/dgx-spark" {args}'
    )
    return ex.command(command, timeout=timeout)
