from __future__ import annotations

from typing import Any
from urllib.parse import quote

import requests

from .config import load_secrets, save_secrets

HF_BASE = "https://huggingface.co"
HF_API = HF_BASE + "/api"


def _token(value: str | None = None) -> str:
    if value is not None:
        return str(value or "").strip()
    return str(load_secrets().get("hf_token") or "").strip()


def headers(value: str | None = None) -> dict[str, str]:
    token = _token(value)
    return {"Authorization": f"Bearer {token}"} if token else {}


def token_status(value: str | None = None, *, timeout: float = 15.0) -> dict[str, Any]:
    """Return safe Hugging Face credential status without ever returning the token."""
    token = _token(value)
    if not token:
        return {
            "configured": False,
            "valid": False,
            "username": "",
            "message": "No Hugging Face access token is configured. Public repositories can still be downloaded.",
        }
    try:
        response = requests.get(HF_API + "/whoami-v2", headers=headers(token), timeout=timeout)
    except Exception as exc:
        return {
            "configured": True,
            "valid": None,
            "username": "",
            "message": f"Hugging Face could not be reached: {exc}",
        }
    if response.status_code == 200:
        data = response.json() if response.content else {}
        auth = data.get("auth") if isinstance(data, dict) else {}
        access = auth.get("accessToken") if isinstance(auth, dict) else {}
        role = str(access.get("role") or "") if isinstance(access, dict) else ""
        return {
            "configured": True,
            "valid": True,
            "username": str(data.get("name") or data.get("fullname") or ""),
            "role": role,
            "message": "Hugging Face token is valid.",
        }
    if response.status_code in {401, 403}:
        return {
            "configured": True,
            "valid": False,
            "username": "",
            "message": "The stored Hugging Face token is invalid, expired, or does not have permission to authenticate.",
        }
    return {
        "configured": True,
        "valid": None,
        "username": "",
        "message": f"Hugging Face returned HTTP {response.status_code} while checking the token.",
    }


def save_token(value: str) -> dict[str, Any]:
    value = str(value or "").strip()
    if len(value) < 12:
        raise ValueError("Enter a Hugging Face user access token.")
    status = token_status(value)
    if status.get("valid") is not True:
        raise ValueError(status.get("message") or "Hugging Face token validation failed.")
    secrets = load_secrets()
    secrets["hf_token"] = value
    secrets["hf_token_legacy_migrated"] = True
    save_secrets(secrets)
    return token_status()


def remove_token() -> dict[str, Any]:
    secrets = load_secrets()
    secrets.pop("hf_token", None)
    secrets["hf_token_legacy_migrated"] = True
    save_secrets(secrets)
    return token_status()


def _resolve_probe(repo: str, filename: str, token: str, timeout: float) -> requests.Response:
    url = f"{HF_BASE}/{quote(repo, safe='/')}/resolve/main/{quote(filename, safe='/')}"
    # A one-byte range avoids transferring a multi-gigabyte model merely to test access.
    probe_headers = headers(token)
    probe_headers["Range"] = "bytes=0-0"
    return requests.get(url, headers=probe_headers, timeout=timeout, stream=True, allow_redirects=False)


def repo_access(repo: str, filename: str = "", *, token: str | None = None, timeout: float = 20.0) -> dict[str, Any]:
    """Check whether the configured account can actually resolve a repository file.

    Hugging Face metadata for gated repositories is often public even when file access is
    denied, so this intentionally probes a real file rather than trusting repo_info alone.
    """
    repo = str(repo or "").strip().strip("/")
    token_value = _token(token)
    result: dict[str, Any] = {
        "repo": repo,
        "filename": str(filename or ""),
        "token_configured": bool(token_value),
        "accessible": False,
        "gated": False,
        "private": False,
        "status_code": None,
        "reason": "",
        "model_url": f"{HF_BASE}/{repo}",
    }
    if not repo or "/" not in repo:
        result["reason"] = "Invalid Hugging Face repository ID."
        return result
    try:
        meta = requests.get(HF_API + "/models/" + quote(repo, safe="/"), headers=headers(token_value), timeout=timeout)
        result["status_code"] = meta.status_code
        if meta.status_code == 200:
            data = meta.json() if meta.content else {}
            result["gated"] = bool(data.get("gated"))
            result["private"] = bool(data.get("private"))
            if not filename:
                siblings = data.get("siblings") or []
                candidates = []
                for item in siblings:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("rfilename") or "")
                    if name.endswith((".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".json")):
                        candidates.append(name)
                filename = candidates[0] if candidates else "README.md"
                result["filename"] = filename
        elif meta.status_code == 404:
            result["reason"] = "Repository was not found or is not visible to this Hugging Face account."
            return result
        elif meta.status_code in {401, 403}:
            result["reason"] = "The Hugging Face token is invalid or does not have permission to view this repository."
            return result
        else:
            result["reason"] = f"Hugging Face returned HTTP {meta.status_code} while inspecting the repository."
            return result

        probe = _resolve_probe(repo, filename, token_value, timeout)
        result["status_code"] = probe.status_code
        probe.close()
        if probe.status_code in {200, 206, 302, 303, 307, 308}:
            result["accessible"] = True
            result["reason"] = "Repository file access is authorized."
            return result
        if probe.status_code in {401, 403}:
            if result["gated"]:
                if not token_value:
                    result["reason"] = "This is a gated repository. Add a Hugging Face token and accept the model terms on Hugging Face first."
                else:
                    result["reason"] = "The configured Hugging Face account does not currently have access to this gated repository. Accept/request access on the model page, then retry."
            else:
                result["reason"] = "Access was denied. Check the Hugging Face token scope and repository permissions."
            return result
        if probe.status_code == 404:
            result["reason"] = f"The repository is visible, but {filename} could not be resolved."
            return result
        if probe.status_code == 429:
            result["reason"] = "Hugging Face rate-limited the access check. Wait briefly and retry."
            return result
        result["reason"] = f"Hugging Face returned HTTP {probe.status_code} while checking file access."
        return result
    except Exception as exc:
        result["reason"] = f"Hugging Face access check failed: {exc}"
        return result


def explain_download_error(output: str, repo: str = "") -> str:
    text = str(output or "").strip()
    low = text.lower()
    model_url = f"{HF_BASE}/{repo}" if repo else HF_BASE
    if "requires approval" in low or "gated repo" in low or "gated repository" in low or "access denied" in low:
        return (
            "Hugging Face denied access to this gated model. Configure a valid Hugging Face token in "
            f"Command Center Settings and accept/request access on {model_url}."
        )
    if "401" in low or "invalid token" in low or "unauthorized" in low:
        return "The Hugging Face token is missing, invalid, expired, or does not have the required read permission."
    if "403" in low or "forbidden" in low:
        return "Hugging Face returned 403 Forbidden. Check the token scope and whether this account has accepted the model terms."
    if "429" in low or "rate limit" in low:
        return "Hugging Face rate-limited the download. Wait briefly and retry."
    if "no space left" in low or "disk quota" in low:
        return "The Spark does not have enough free storage for this model."
    # Keep the useful tail, but strip terminal color escapes so it renders cleanly in the dashboard.
    import re
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return clean[-5000:] or "Model download failed for an unknown reason."
