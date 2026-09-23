from __future__ import annotations

import json
import re
import shlex
import threading
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

import requests

from .backend_versions import image as backend_image, capture_digest
from .config import load_config, load_secrets
from .hf_auth import headers as hf_headers, explain_download_error
from .executor import Executor, Node
from .paths import DATA_DIR

HF_API = "https://huggingface.co/api"
META_FILE = DATA_DIR / "image-model-assets.json"
_META_LOCK = threading.Lock()

CATEGORY_DIRS = {
    "checkpoint": "checkpoints",
    "diffusion_model": "diffusion_models",
    "text_encoder": "text_encoders",
    "vae": "vae",
    "lora": "loras",
    "embedding": "embeddings",
    "controlnet": "controlnet",
    "upscaler": "upscale_models",
    "clip_vision": "clip_vision",
}
CATEGORY_LABELS = {
    "checkpoint": "Checkpoint",
    "diffusion_model": "Diffusion / UNet model",
    "text_encoder": "Text encoder",
    "vae": "VAE",
    "lora": "LoRA",
    "embedding": "Embedding",
    "controlnet": "ControlNet",
    "upscaler": "Upscaler",
    "clip_vision": "CLIP Vision",
}
DASHBOARD_CAPABLE = {"checkpoint", "lora", "vae", "upscaler"}
MODEL_EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin"}


def _nodes(cfg=None) -> list[Node]:
    cfg = cfg or load_config()
    user = cfg["cluster"].get("ssh_user", "")
    return [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]


def _node(node_name: str, cfg=None) -> Node:
    for node in _nodes(cfg):
        if node.name == node_name:
            return node
    raise RuntimeError(f"Unknown node: {node_name}")


def _comfy_workdir(ex: Executor) -> str:
    p = ex.command(
        r'''if [ -d "$HOME/dgx-spark-playbooks/nvidia/playbook-comfyui" ]; then
  printf '%s' "$HOME/dgx-spark-playbooks/nvidia/playbook-comfyui"
elif [ -d "$HOME/dgx-spark-playbooks/nvidia/station-comfyui" ]; then
  printf '%s' "$HOME/dgx-spark-playbooks/nvidia/station-comfyui"
else
  exit 1
fi''',
        timeout=20,
    )
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError("ComfyUI is not installed on this Spark. Deploy a ComfyUI workload first.")
    return p.stdout.strip()


def _load_meta() -> dict[str, Any]:
    try:
        value = json.loads(META_FILE.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _save_meta(value: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = META_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(META_FILE)


def _meta_key(node: str, category: str, filename: str) -> str:
    return f"{node}|{category}|{filename}"


def category_info() -> list[dict[str, Any]]:
    return [
        {
            "id": key,
            "name": CATEGORY_LABELS[key],
            "directory": directory,
            "dashboard_capable": key in DASHBOARD_CAPABLE,
            "description": {
                "checkpoint": "Single-file checkpoint. Verified SD/SDXL-style checkpoints and recognized FLUX bundles can be used directly in DGX Image Studio; unknown architectures remain ComfyUI-only until an execution profile exists.",
                "diffusion_model": "Standalone diffusion/UNet/DiT weight. Available to ComfyUI; dashboard use requires a matching engine profile.",
                "text_encoder": "Standalone CLIP/T5/Qwen text encoder for component-based workflows.",
                "vae": "VAE override. Usable by compatible dashboard checkpoint workflows and ComfyUI.",
                "lora": "LoRA adapter. Appears in compatible dashboard LoRA selectors and ComfyUI.",
                "embedding": "Textual-inversion embedding for ComfyUI workflows.",
                "controlnet": "ControlNet model for ComfyUI workflows.",
                "upscaler": "ESRGAN/RealESRGAN-style upscaler. Appears in the dashboard Extras upscaler list when ComfyUI recognizes it.",
                "clip_vision": "CLIP Vision encoder for reference-image workflows in ComfyUI.",
            }[key],
        }
        for key, directory in CATEGORY_DIRS.items()
    ]


def infer_category(filename: str) -> str:
    value = str(filename or "").lower().replace("\\", "/")
    stem = PurePosixPath(value).name
    if "controlnet" in value or "/controlnet" in value:
        return "controlnet"
    if "upscal" in value or "esrgan" in value or "realesrgan" in value or "ultrasharp" in value:
        return "upscaler"
    if "lora" in value or value.startswith("loras/") or "/loras/" in value:
        return "lora"
    if "vae" in stem or stem in {"ae.safetensors", "ae.ckpt", "autoencoder.safetensors"} or "autoencoder" in stem or value.startswith("vae/") or "/vae/" in value:
        return "vae"
    if "clip_vision" in value or "vision" in stem and "clip" in stem:
        return "clip_vision"
    if any(x in value for x in ("text_encoder", "text-encoder", "/clip/", "t5xxl", "qwen3vl", "mistral_3_small_flux2", "mistral-3-small-flux2")):
        return "text_encoder"
    if any(x in value for x in ("unet", "diffusion_model", "transformer")) or any(x in stem for x in ("flux2", "flux.2", "flux-2")) and "vae" not in stem:
        return "diffusion_model"
    if "embedding" in value or "textual_inversion" in value:
        return "embedding"
    return "checkpoint"


def _safe_repo(repo: str) -> str:
    repo = str(repo or "").strip().strip("/")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Hugging Face repo must look like owner/model")
    return repo


def _safe_remote_file(filename: str) -> str:
    filename = str(filename or "").strip().replace("\\", "/").lstrip("/")
    parts = PurePosixPath(filename).parts
    if not filename or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Invalid repository filename")
    if PurePosixPath(filename).suffix.lower() not in MODEL_EXTENSIONS:
        raise ValueError("Only supported model weight files can be installed")
    return filename


def _safe_dest_name(name: str, source_file: str) -> str:
    raw = str(name or "").strip() or PurePosixPath(source_file).name
    raw = raw.replace("\\", "/").split("/")[-1]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.()+ -]{0,220}", raw):
        raise ValueError("Destination filename contains unsupported characters")
    if Path(raw).suffix.lower() not in MODEL_EXTENSIONS:
        raise ValueError("Destination filename must keep a supported model extension")
    return raw


def search_huggingface(query: str, limit: int = 20) -> list[dict[str, Any]]:
    query = str(query or "").strip()
    if len(query) < 2:
        return []
    limit = max(1, min(int(limit), 40))
    response = requests.get(
        HF_API + "/models",
        params={"search": query, "limit": limit, "sort": "downloads", "direction": -1},
        headers=hf_headers(),
        timeout=20,
    )
    response.raise_for_status()
    rows = response.json()
    out = []
    for item in rows if isinstance(rows, list) else []:
        if not isinstance(item, dict):
            continue
        repo = str(item.get("id") or item.get("modelId") or "")
        if "/" not in repo:
            continue
        tags = [str(x) for x in (item.get("tags") or []) if isinstance(x, str)]
        pipeline = str(item.get("pipeline_tag") or "")
        relevant = pipeline in {"text-to-image", "image-to-image", "unconditional-image-generation"} or any(
            x in tags for x in ("diffusers", "stable-diffusion", "stable-diffusion-xl", "flux", "text-to-image")
        )
        family = None
        try:
            from .image_families import detect_family
            family = detect_family(repo)
        except Exception:
            family = None
        out.append({
            "id": repo,
            "pipeline_tag": pipeline,
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "private": bool(item.get("private")),
            "gated": item.get("gated") or False,
            "tags": tags[:40],
            "image_relevant": relevant,
            "family_id": family.get("id") if family else "",
            "family_name": family.get("name") if family else "",
            "family_ready": bool(family),
        })
    out.sort(key=lambda x: (not x["image_relevant"], -x["downloads"], x["id"].lower()))
    return out


def _file_guidance(repo: str, name: str, category: str, family_id: str = "") -> dict[str, Any]:
    """Explain a repository weight's role without assuming every SafeTensor is a checkpoint."""
    low = str(name or "").lower().replace("\\", "/")
    base = PurePosixPath(low).name
    role = CATEGORY_LABELS.get(category, category.replace("_", " ").title())
    purpose = {
        "checkpoint": "Complete checkpoint when the architecture actually packages model, text encoder, and VAE together.",
        "diffusion_model": "Core diffusion/transformer weights. Requires the matching text encoder and VAE unless the family says otherwise.",
        "text_encoder": "Prompt encoder component. This is not a complete image model by itself.",
        "vae": "Image autoencoder/VAE component. This is not a complete image model by itself.",
        "lora": "Adapter applied on top of a compatible base model.",
        "controlnet": "Conditioning/control model used with a compatible base model.",
        "upscaler": "Image upscaling model, not a generative checkpoint.",
        "clip_vision": "Vision encoder used by reference-image workflows.",
        "embedding": "Textual-inversion embedding, not a complete model.",
    }.get(category, "Model component for advanced/manual ComfyUI workflows.")
    recommended = False
    required = False
    warning = ""
    destination = CATEGORY_DIRS.get(category, "checkpoints")
    if family_id == "flux2-dev":
        if base == "flux2_dev_fp8mixed.safetensors":
            recommended = required = True; role = "Diffusion model"; destination = "diffusion_models"
        elif base == "mistral_3_small_flux2_fp8.safetensors":
            recommended = required = True; role = "Text encoder"; destination = "text_encoders"
        elif base == "flux2-vae.safetensors":
            recommended = required = True; role = "VAE / autoencoder"; destination = "vae"
        elif base == "ae.safetensors":
            role = "VAE / autoencoder"
            warning = "Support component only. Do not install this as the primary Flux 2 Dev model or load it with CheckpointLoaderSimple."
        elif base == "flux2-dev.safetensors":
            role = "Full diffusion weights"
            warning = "Large original weight file. DGX Command Center recommends the ComfyUI split FP8 bundle for Image Studio instead."
    elif family_id in {"flux2-klein-4b", "flux2-klein-base-4b"}:
        if category == "diffusion_model":
            role = "Diffusion / transformer weights"
            warning = "Advanced repository file. Use Install complete model for the verified DGX Spark package, which also installs the matching Qwen text encoder and FLUX.2 VAE."
        elif category in {"vae", "text_encoder"}:
            warning = "Component/support file only. Use Install complete model to get the verified matching set and destination folders."
    elif category in {"vae", "text_encoder", "lora", "controlnet", "upscaler", "clip_vision", "embedding"}:
        warning = "Component/support file only. It should not be selected as the primary image checkpoint."
    return {"role": role, "purpose": purpose, "recommended": recommended, "required": required, "destination_dir": destination, "warning": warning}


def repo_files(repo: str) -> dict[str, Any]:
    repo = _safe_repo(repo)
    response = requests.get(HF_API + "/models/" + quote(repo, safe="/"), headers=hf_headers(), timeout=20)
    response.raise_for_status()
    data = response.json()
    family = None
    try:
        from .image_families import detect_family
        family = detect_family(repo)
    except Exception:
        family = None
    family_id = family.get("id") if family else ""
    files = []
    for item in data.get("siblings") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("rfilename") or "")
        if PurePosixPath(name).suffix.lower() not in MODEL_EXTENSIONS:
            continue
        size = 0
        if isinstance(item.get("lfs"), dict):
            try:
                size = int(item["lfs"].get("size") or 0)
            except Exception:
                size = 0
        category = infer_category(name)
        files.append({
            "name": name,
            "size_bytes": size,
            "category": category,
            **_file_guidance(repo, name, category, family_id),
        })
    files.sort(key=lambda x: (not x.get("recommended", False), x["category"], x["name"].lower()))
    return {
        "id": repo,
        "pipeline_tag": data.get("pipeline_tag") or "",
        "gated": data.get("gated") or False,
        "private": bool(data.get("private")),
        "files": files,
        "family_id": family.get("id") if family else "",
        "family_name": family.get("name") if family else "",
        "family_ready": bool(family),
        "guidance": (
            "Use Install complete model. Flux 2 Dev is component-based: diffusion weights, text encoder, and VAE must be installed into their matching ComfyUI folders."
            if family_id == "flux2-dev" else
            "Use Install complete model. Flux 2 Klein is component-based: the diffusion model, Qwen text encoder, and FLUX.2 VAE are installed together as one verified Image Studio engine."
            if family_id in {"flux2-klein-4b", "flux2-klein-base-4b"} else
            "Files are classified by role. Select several components to queue them together, or use the manual single-file controls for explicit overrides."
        ),
    }


def scan_assets(cfg=None) -> list[dict[str, Any]]:
    meta = _load_meta()
    rows: list[dict[str, Any]] = []
    for node in _nodes(cfg):
        ex = Executor(node)
        if not node.local and not ex.reachable():
            continue
        try:
            work = _comfy_workdir(ex)
        except Exception:
            continue
        # One compact remote command is much faster than stat-ing every file over SSH.
        cases = []
        for category, directory in CATEGORY_DIRS.items():
            cases.append(
                f'''if [ -d {shlex.quote(work + "/models/" + directory)} ]; then\n'''
                f'''  find {shlex.quote(work + "/models/" + directory)} -type f \\\n'''
                f'''    \\( -name '*.safetensors' -o -name '*.ckpt' -o -name '*.pt' -o -name '*.pth' -o -name '*.bin' \\) -print0 2>/dev/null | \\\n'''
                f'''  while IFS= read -r -d '' f; do size=$(stat -c %s "$f" 2>/dev/null || echo 0); mtime=$(stat -c %Y "$f" 2>/dev/null || echo 0); rel=${{f#{shlex.quote(work + "/models/" + directory + "/")}}}; printf '%s\\t%s\\t%s\\t%s\\n' {shlex.quote(category)} "$rel" "$size" "$mtime"; done\n'''
                f'''fi'''
            )
        p = ex.command("\n".join(cases), timeout=180)
        for line in p.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) != 4:
                continue
            category, filename, size, mtime = parts
            if category not in CATEGORY_DIRS:
                continue
            key = _meta_key(node.name, category, filename)
            record = meta.get(key) if isinstance(meta.get(key), dict) else {}
            detected_category = infer_category(record.get("source_file") or filename)
            misplaced = category == "checkpoint" and detected_category != "checkpoint"
            rows.append({
                "node": node.name,
                "category": category,
                "category_name": CATEGORY_LABELS.get(category, category),
                "detected_category": detected_category,
                "misplaced": misplaced,
                "classification_warning": (
                    f"This file looks like {CATEGORY_LABELS.get(detected_category, detected_category)}, not a complete checkpoint. It will not be offered as an Image Studio engine."
                    if misplaced else ""
                ),
                "filename": filename,
                "size_bytes": int(size or 0),
                "mtime": int(mtime or 0),
                "repo": record.get("repo") or "",
                "source_file": record.get("source_file") or "",
                "dashboard_capable": category in DASHBOARD_CAPABLE and not misplaced,
                "dashboard_mode": (
                    "checkpoint" if category == "checkpoint" else
                    "lora" if category == "lora" else
                    "vae" if category == "vae" else
                    "upscale" if category == "upscaler" else "comfyui"
                ),
            })
    rows.sort(key=lambda x: (x["category"], x["filename"].lower(), x["node"]))
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        k = (row["category"], row["filename"])
        counts[k] = counts.get(k, 0) + 1
    for row in rows:
        row["copies"] = counts[(row["category"], row["filename"])]
    return rows


def install_asset(
    node_name: str,
    repo: str,
    source_file: str,
    category: str,
    *,
    destination_name: str = "",
    cfg=None,
) -> dict[str, Any]:
    repo = _safe_repo(repo)
    source_file = _safe_remote_file(source_file)
    if category not in CATEGORY_DIRS:
        raise ValueError("Unsupported image model category")
    dest_name = _safe_dest_name(destination_name, source_file)
    node = _node(node_name, cfg)
    ex = Executor(node)
    work = _comfy_workdir(ex)
    target = f"{work}/models/{CATEGORY_DIRS[category]}"
    token = str(load_secrets().get("hf_token") or "")
    runtime = backend_image("vllm_image")
    # Read the credential from stdin inside the remote shell. This keeps it out of
    # the SSH command line, Docker command line, operation payload, and logs.
    cmd = (
        'IFS= read -r HF_TOKEN || true; export HF_TOKEN; ' +
        f"mkdir -p {shlex.quote(target)} \"$HOME/.cache/huggingface\" && "
        f"docker pull {shlex.quote(runtime)} >/dev/null && "
        f"docker run --rm -e HF_TOKEN "
        f"-e DGXCC_REPO={shlex.quote(repo)} -e DGXCC_FILE={shlex.quote(source_file)} -e DGXCC_DEST={shlex.quote(dest_name)} "
        f"-v \"$HOME/.cache/huggingface:/root/.cache/huggingface\" "
        f"-v {shlex.quote(target)}:/dgxcc-target "
        f"--entrypoint /bin/bash {shlex.quote(runtime)} -lc "
        + shlex.quote(
            'set -e; '
            'export HF_HUB_DISABLE_UPDATE_CHECK=1 HF_HUB_DISABLE_PROGRESS_BARS=1 NO_COLOR=1; '
            'src=$(hf download "$DGXCC_REPO" "$DGXCC_FILE" --quiet); '
            'test -n "$src"; test -s "$src"; '
            'cp -f -- "$src" "/dgxcc-target/$DGXCC_DEST"; '
            'test -s "/dgxcc-target/$DGXCC_DEST"'
        )
    )
    p = ex.command(cmd, timeout=21600, input_text=token + "\n")
    if p.returncode != 0:
        raise RuntimeError(explain_download_error((p.stderr or p.stdout), repo))
    capture_digest(node, "vllm_image", runtime)
    verify = ex.command(
        f"stat -c '%s' {shlex.quote(target + '/' + dest_name)}",
        timeout=20,
    )
    if verify.returncode != 0:
        raise RuntimeError("Downloaded image model could not be verified on the target Spark")
    size = int(verify.stdout.strip() or 0)
    with _META_LOCK:
        meta = _load_meta()
        meta[_meta_key(node.name, category, dest_name)] = {
            "repo": repo,
            "source_file": source_file,
            "category": category,
            "filename": dest_name,
        }
        _save_meta(meta)
    return {
        "node": node.name,
        "repo": repo,
        "source_file": source_file,
        "category": category,
        "filename": dest_name,
        "size_bytes": size,
        "dashboard_capable": category in DASHBOARD_CAPABLE,
    }


def install_package(
    node_name: str,
    components: list[dict[str, Any]],
    *,
    package_name: str = "Image model package",
    cfg=None,
    report=None,
) -> dict[str, Any]:
    """Install several repository assets as one queued model-package operation.

    This is the safe batch path for component-based models and advanced manual
    installs. Each component retains its own role/category and destination, while
    the user only has to submit one operation per target Spark.
    """
    if not isinstance(components, list) or not components:
        raise ValueError("Choose at least one model component")
    if len(components) > 32:
        raise ValueError("A model package can contain at most 32 components")
    normalized: list[dict[str, str]] = []
    for item in components:
        if not isinstance(item, dict):
            raise ValueError("Every model component must be an object")
        repo = _safe_repo(item.get("repo") or "")
        source_file = _safe_remote_file(item.get("source_file") or item.get("file") or "")
        category = str(item.get("category") or infer_category(source_file))
        if category not in CATEGORY_DIRS:
            raise ValueError(f"Unsupported image model category: {category}")
        destination_name = _safe_dest_name(item.get("destination_name") or item.get("destination") or "", source_file)
        normalized.append({
            "repo": repo,
            "source_file": source_file,
            "category": category,
            "destination_name": destination_name,
        })

    installed: list[dict[str, Any]] = []
    total = len(normalized)
    for index, item in enumerate(normalized, 1):
        if report:
            pct = 8 + int((index - 1) / max(1, total) * 76)
            report(
                "downloading", pct,
                f"Installing component {index}/{total}: {item['destination_name']} ({CATEGORY_LABELS.get(item['category'], item['category'])})",
            )
        installed.append(install_asset(
            node_name, item["repo"], item["source_file"], item["category"],
            destination_name=item["destination_name"], cfg=cfg,
        ))

    # Refresh ComfyUI once after the complete package is present rather than after
    # every part. A stopped/nonstandard container is harmless here; inventory will
    # still be refreshed on the next runtime start.
    try:
        node = _node(node_name, cfg)
        if report:
            report("refreshing", 88, f"Refreshing ComfyUI after installing {total} components")
        Executor(node).command("docker restart comfyui >/dev/null 2>&1 || true", timeout=120)
    except Exception:
        pass
    try:
        from .comfy_api import _OPTIONS_CACHE
        _OPTIONS_CACHE.clear()
    except Exception:
        pass
    if report:
        report("verifying", 96, f"Installed {total} components for {package_name}")
    return {
        "node": node_name,
        "package_name": str(package_name or "Image model package"),
        "component_count": total,
        "components": installed,
        "ready": True,
    }


def remove_asset(node_name: str, category: str, filename: str, cfg=None) -> dict[str, Any]:
    if category not in CATEGORY_DIRS:
        raise ValueError("Unsupported image model category")
    filename = str(filename or "").strip().replace("\\", "/")
    if not filename or filename.startswith("/") or ".." in PurePosixPath(filename).parts:
        raise ValueError("Invalid model filename")
    node = _node(node_name, cfg)
    ex = Executor(node)
    work = _comfy_workdir(ex)
    base = f"{work}/models/{CATEGORY_DIRS[category]}"
    target = f"{base}/{filename}"
    p = ex.command(f"test -f {shlex.quote(target)} && rm -f -- {shlex.quote(target)}", timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"Model asset was not found on {node_name}")
    with _META_LOCK:
        meta = _load_meta()
        meta.pop(_meta_key(node.name, category, filename), None)
        _save_meta(meta)
    return {"node": node.name, "category": category, "filename": filename}
