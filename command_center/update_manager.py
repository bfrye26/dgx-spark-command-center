from __future__ import annotations

import hashlib
import hmac
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import requests

from . import __version__
from .config import load_config

UPSTREAMS = {
    "vLLM": "vllm-project/vllm",
    "vLLM-Omni": "vllm-project/vllm-omni",
    "ComfyUI": "comfyanonymous/ComfyUI",
    "NVIDIA DGX Spark playbooks": "NVIDIA/dgx-spark-playbooks",
}


def dependency_updates():
    out = []
    for name, repo in UPSTREAMS.items():
        try:
            if name == "NVIDIA DGX Spark playbooks":
                r = requests.get(f"https://api.github.com/repos/{repo}/commits", params={"per_page": 1}, timeout=15)
                r.raise_for_status()
                item = r.json()[0]
                out.append({"name": name, "latest": item.get("sha", "")[:12], "published": item.get("commit", {}).get("committer", {}).get("date"), "type": "commit"})
            else:
                r = requests.get(f"https://api.github.com/repos/{repo}/releases/latest", timeout=15)
                r.raise_for_status()
                item = r.json()
                out.append({"name": name, "latest": item.get("tag_name"), "published": item.get("published_at"), "url": item.get("html_url"), "type": "release"})
        except Exception as exc:
            out.append({"name": name, "error": str(exc)})
    return out


def command_center_check():
    cfg = load_config()
    feed = cfg.get("updates", {}).get("feed_url", "")
    result = {
        "current": __version__,
        "feed_url": feed,
        "available": None,
        "upgrade_engine": "transactional-v2",
        "rollback_snapshots": int(cfg.get("upgrades", {}).get("keep_snapshots", 3) or 3),
        "workers_transactional": True,
    }
    if not feed:
        result["note"] = "No Command Center release feed is configured. Use the V5.2 upgrade dialog with a local ZIP/HTTPS release, or run ./upgrade from an extracted package."
        return result
    try:
        r = requests.get(feed, timeout=15)
        r.raise_for_status()
        data = r.json()
        result.update({"available": data.get("version"), "url": data.get("url"), "sha256": data.get("sha256"), "notes": data.get("notes", "")})
    except Exception as exc:
        result["error"] = str(exc)
    return result


def _safe_extract(source: Path, destination: Path):
    root = destination.resolve()
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe archive path: {member.filename}")
            mode = member.external_attr >> 16
            if mode and (mode & 0o170000) == 0o120000:
                raise RuntimeError(f"Archive symlinks are not accepted: {member.filename}")
        archive.extractall(destination)


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, target: Path):
    if not url.startswith("https://"):
        raise RuntimeError("Remote updates require HTTPS")
    with requests.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with target.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    handle.write(chunk)


def _prepare_source(path_or_url: str, expected_sha256: str | None = None):
    temp_zip = None
    source = path_or_url
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        if not expected_sha256:
            raise RuntimeError("Remote updates require the release SHA-256 checksum")
        fd, name = tempfile.mkstemp(suffix=".zip")
        os.close(fd)
        temp_zip = Path(name)
        _download(path_or_url, temp_zip)
        source = str(temp_zip)
    source_path = Path(source).expanduser().resolve()
    if not source_path.exists():
        raise RuntimeError(f"Package not found: {source_path}")
    actual_sha256 = _sha256(source_path)
    if expected_sha256 and not hmac.compare_digest(actual_sha256.lower(), expected_sha256.strip().lower()):
        if temp_zip:
            temp_zip.unlink(missing_ok=True)
        raise RuntimeError(f"Package checksum mismatch: expected {expected_sha256}, got {actual_sha256}")
    temp_dir = Path(tempfile.mkdtemp(prefix="dgxcc-update-"))
    _safe_extract(source_path, temp_dir)
    children = [p for p in temp_dir.iterdir() if p.is_dir()]
    package_root = children[0] if len(children) == 1 and (children[0] / "VERSION").exists() else temp_dir
    return package_root, actual_sha256, temp_dir, temp_zip


def plan_package(path_or_url: str, *, expected_sha256: str | None = None, update_workers: bool = True):
    package_root, actual_sha256, temp_dir, temp_zip = _prepare_source(path_or_url, expected_sha256)
    try:
        from .upgrade_engine import plan_upgrade
        plan = plan_upgrade(package_root, controller_only=not update_workers)
        plan["sha256"] = actual_sha256
        return plan
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        if temp_zip:
            temp_zip.unlink(missing_ok=True)


def apply_package(path_or_url: str, *, update_workers=True, expected_sha256: str | None = None):
    package_root, actual_sha256, temp_dir, temp_zip = _prepare_source(path_or_url, expected_sha256)
    try:
        from .upgrade_engine import run_upgrade
        result = run_upgrade(
            package_root,
            controller_only=not update_workers,
            defer_service_restart=True,
        )
        result["sha256"] = actual_sha256
        result["dashboard_restart_scheduled"] = result.get("status") not in {"already-current"}
        return result
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        if temp_zip:
            temp_zip.unlink(missing_ok=True)
