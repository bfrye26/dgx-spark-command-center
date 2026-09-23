from __future__ import annotations

import time
from typing import Any

from .comfy_api import health as comfy_health, is_comfyui_record, runtime_options as comfy_runtime_options
from .config import load_config
from .executor import Executor
from .hf_auth import repo_access
from .image_models import install_asset
from .manifests import Catalog
from .record_utils import record_node
from .registry import Registry
from .workloads import WorkloadManager


# Family bundles are deliberately conservative: a bundle is only advertised as
# "Image Studio ready" when Command Center has an execution graph for it and can
# verify the model in a running ComfyUI service. Individual asset installation
# remains available under Advanced for architectures not yet integrated.
IMAGE_FAMILIES: dict[str, dict[str, Any]] = {
    "flux2-dev": {
        "id": "flux2-dev",
        "name": "Flux 2 Dev",
        "family": "flux2",
        "summary": "FLUX.2 development model installed as the three components ComfyUI actually needs: diffusion model, Mistral text encoder, and VAE.",
        "gated": False,
        "license": "FLUX Non-Commercial License",
        "access_repo": "Comfy-Org/flux2-dev",
        "access_file": "split_files/diffusion_models/flux2_dev_fp8mixed.safetensors",
        "aliases": [
            "black-forest-labs/flux.2-dev",
            "black-forest-labs/flux2-dev",
            "comfy-org/flux2-dev",
            "flux.2-dev",
            "flux2-dev",
            "flux 2 dev",
        ],
        "recommended_variant": "spark-fp8-split",
        "variants": {
            "spark-fp8-split": {
                "id": "spark-fp8-split",
                "name": "DGX Spark FP8 split bundle · recommended",
                "summary": "Uses ComfyUI's split FLUX.2 layout. This avoids mistaking ae.safetensors or another support file for a complete checkpoint.",
                "approx_bytes": 52000000000,
                "components": [
                    {
                        "repo": "Comfy-Org/flux2-dev",
                        "file": "split_files/diffusion_models/flux2_dev_fp8mixed.safetensors",
                        "category": "diffusion_model",
                        "destination": "flux2_dev_fp8mixed.safetensors",
                        "role": "Diffusion model",
                        "required": True,
                    },
                    {
                        "repo": "Comfy-Org/flux2-dev",
                        "file": "split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors",
                        "category": "text_encoder",
                        "destination": "mistral_3_small_flux2_fp8.safetensors",
                        "role": "Text encoder",
                        "required": True,
                    },
                    {
                        "repo": "Comfy-Org/flux2-dev",
                        "file": "split_files/vae/flux2-vae.safetensors",
                        "category": "vae",
                        "destination": "flux2-vae.safetensors",
                        "role": "VAE / autoencoder",
                        "required": True,
                    },
                ],
                "image_model": "flux2:flux2_dev_fp8mixed.safetensors",
                "studio_defaults": {"steps": 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "flux2", "flux_guidance": 4.0},
            }
        },
    },
    "flux2-klein-4b": {
        "id": "flux2-klein-4b",
        "name": "Flux 2 Klein 4B",
        "family": "flux2-klein",
        "summary": "Fast FLUX.2 Klein 4B distilled model. Command Center installs the diffusion model, Qwen 3 4B text encoder, and FLUX.2 VAE together as one ComfyUI-ready package.",
        "gated": False,
        "license": "Apache-2.0",
        "access_repo": "black-forest-labs/FLUX.2-klein-4b-fp8",
        "access_file": "flux-2-klein-4b-fp8.safetensors",
        "aliases": [
            "black-forest-labs/flux.2-klein-4b",
            "black-forest-labs/flux2-klein-4b",
            "black-forest-labs/flux.2-klein-4b-fp8",
            "black-forest-labs/flux2-klein-4b-fp8",
            "comfy-org/flux2-klein",
            "flux.2-klein-4b",
            "flux2-klein-4b",
            "flux 2 klein 4b",
        ],
        "recommended_variant": "spark-fp8-split",
        "variants": {
            "spark-fp8-split": {
                "id": "spark-fp8-split",
                "name": "DGX Spark FP8 package · recommended",
                "summary": "One-click ComfyUI package using the official FP8 diffusion model plus the ComfyUI-ready Qwen text encoder and FLUX.2 VAE.",
                "approx_bytes": 12_450_000_000,
                "components": [
                    {
                        "repo": "black-forest-labs/FLUX.2-klein-4b-fp8",
                        "file": "flux-2-klein-4b-fp8.safetensors",
                        "category": "diffusion_model",
                        "destination": "flux-2-klein-4b-fp8.safetensors",
                        "role": "Diffusion model",
                        "required": True,
                        "approx_bytes": 4_070_000_000,
                    },
                    {
                        "repo": "Comfy-Org/flux2-klein",
                        "file": "split_files/text_encoders/qwen_3_4b.safetensors",
                        "category": "text_encoder",
                        "destination": "qwen_3_4b.safetensors",
                        "role": "Qwen 3 4B text encoder",
                        "required": True,
                        "approx_bytes": 8_040_000_000,
                    },
                    {
                        "repo": "Comfy-Org/flux2-dev",
                        "file": "split_files/vae/flux2-vae.safetensors",
                        "category": "vae",
                        "destination": "flux2-vae.safetensors",
                        "role": "FLUX.2 VAE / autoencoder",
                        "required": True,
                        "approx_bytes": 336_000_000,
                    },
                ],
                "image_model": "flux2:flux-2-klein-4b-fp8.safetensors",
                "studio_defaults": {"steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "flux2", "flux_guidance": 1.0},
            }
        },
    },
    "flux2-klein-base-4b": {
        "id": "flux2-klein-base-4b",
        "name": "Flux 2 Klein Base 4B",
        "family": "flux2-klein",
        "summary": "Undistilled FLUX.2 Klein 4B base model for higher-step generation and tuning. Command Center installs all three required ComfyUI components together.",
        "gated": False,
        "license": "Apache-2.0",
        "access_repo": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
        "access_file": "flux-2-klein-base-4b-fp8.safetensors",
        "aliases": [
            "black-forest-labs/flux.2-klein-base-4b",
            "black-forest-labs/flux2-klein-base-4b",
            "black-forest-labs/flux.2-klein-base-4b-fp8",
            "black-forest-labs/flux2-klein-base-4b-fp8",
            "flux.2-klein-base-4b",
            "flux2-klein-base-4b",
            "flux 2 klein base 4b",
        ],
        "recommended_variant": "spark-fp8-split",
        "variants": {
            "spark-fp8-split": {
                "id": "spark-fp8-split",
                "name": "DGX Spark FP8 package · recommended",
                "summary": "One-click ComfyUI package using the official FP8 base diffusion model plus the shared Qwen text encoder and FLUX.2 VAE.",
                "approx_bytes": 12_470_000_000,
                "components": [
                    {
                        "repo": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
                        "file": "flux-2-klein-base-4b-fp8.safetensors",
                        "category": "diffusion_model",
                        "destination": "flux-2-klein-base-4b-fp8.safetensors",
                        "role": "Diffusion model",
                        "required": True,
                        "approx_bytes": 4_090_000_000,
                    },
                    {
                        "repo": "Comfy-Org/flux2-klein",
                        "file": "split_files/text_encoders/qwen_3_4b.safetensors",
                        "category": "text_encoder",
                        "destination": "qwen_3_4b.safetensors",
                        "role": "Qwen 3 4B text encoder",
                        "required": True,
                        "approx_bytes": 8_040_000_000,
                    },
                    {
                        "repo": "Comfy-Org/flux2-dev",
                        "file": "split_files/vae/flux2-vae.safetensors",
                        "category": "vae",
                        "destination": "flux2-vae.safetensors",
                        "role": "FLUX.2 VAE / autoencoder",
                        "required": True,
                        "approx_bytes": 336_000_000,
                    },
                ],
                "image_model": "flux2:flux-2-klein-base-4b-fp8.safetensors",
                "studio_defaults": {"steps": 20, "cfg": 5.0, "sampler_name": "euler", "scheduler": "flux2", "flux_guidance": 5.0},
            }
        },
    },
    "flux1-dev": {
        "id": "flux1-dev",
        "name": "FLUX.1-dev",
        "family": "flux",
        "summary": "High-quality FLUX.1 development model. Non-commercial license and Hugging Face gated access apply.",
        "gated": True,
        "license": "FLUX.1-dev Non-Commercial License",
        "access_repo": "black-forest-labs/FLUX.1-dev",
        "access_file": "flux1-dev.safetensors",
        "aliases": [
            "black-forest-labs/flux.1-dev",
            "black-forest-labs/flux1-dev",
            "comfy-org/flux1-dev",
            "flux.1-dev",
            "flux1-dev",
        ],
        "recommended_variant": "fp8-checkpoint",
        "variants": {
            "fp8-checkpoint": {
                "id": "fp8-checkpoint",
                "name": "FP8 checkpoint · recommended for DGX Spark",
                "summary": "Single-file ComfyUI checkpoint with bundled text encoders. Smaller and simpler to deploy than the full split model.",
                "approx_bytes": 17_200_000_000,
                "components": [
                    {
                        "repo": "Comfy-Org/flux1-dev",
                        "file": "flux1-dev-fp8.safetensors",
                        "category": "checkpoint",
                        "destination": "flux1-dev-fp8.safetensors",
                    }
                ],
                "image_model": "checkpoint:flux1-dev-fp8.safetensors",
                "studio_defaults": {"steps": 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "flux_guidance": 3.5},
            }
        },
    },
    "flux1-schnell": {
        "id": "flux1-schnell",
        "name": "FLUX.1-schnell",
        "family": "flux",
        "summary": "Fast Apache-2.0 FLUX.1 model intended for low-step generation.",
        "gated": False,
        "license": "Apache-2.0",
        "access_repo": "Comfy-Org/flux1-schnell",
        "access_file": "flux1-schnell-fp8.safetensors",
        "aliases": [
            "black-forest-labs/flux.1-schnell",
            "black-forest-labs/flux1-schnell",
            "comfy-org/flux1-schnell",
            "flux.1-schnell",
            "flux1-schnell",
        ],
        "recommended_variant": "fp8-checkpoint",
        "variants": {
            "fp8-checkpoint": {
                "id": "fp8-checkpoint",
                "name": "FP8 checkpoint · recommended for DGX Spark",
                "summary": "Single-file ComfyUI checkpoint for fast four-step generation.",
                "approx_bytes": 17_200_000_000,
                "components": [
                    {
                        "repo": "Comfy-Org/flux1-schnell",
                        "file": "flux1-schnell-fp8.safetensors",
                        "category": "checkpoint",
                        "destination": "flux1-schnell-fp8.safetensors",
                    }
                ],
                "image_model": "checkpoint:flux1-schnell-fp8.safetensors",
                "studio_defaults": {"steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "flux_guidance": 3.5},
            }
        },
    },
}


def detect_family(repo_or_name: str) -> dict[str, Any] | None:
    value = str(repo_or_name or "").strip().lower()
    if not value:
        return None
    basename = value.split("/")[-1]
    for family in IMAGE_FAMILIES.values():
        aliases = [str(x).lower() for x in family.get("aliases") or []]
        if value in aliases:
            return family
        if any(basename == alias for alias in aliases if "/" not in alias):
            return family
    return None


def catalog() -> list[dict[str, Any]]:
    rows = []
    for family in IMAGE_FAMILIES.values():
        variant = family["variants"][family["recommended_variant"]]
        rows.append({
            "id": family["id"],
            "name": family["name"],
            "family": family["family"],
            "summary": family["summary"],
            "gated": bool(family.get("gated")),
            "license": family.get("license") or "",
            "access_repo": family.get("access_repo") or "",
            "recommended_variant": family["recommended_variant"],
            "variant": variant,
        })
    return rows


def plan(family_id: str, variant_id: str = "") -> dict[str, Any]:
    family = IMAGE_FAMILIES.get(str(family_id or ""))
    if not family:
        raise ValueError("Unsupported image model family")
    variant_id = str(variant_id or family["recommended_variant"])
    variant = family.get("variants", {}).get(variant_id)
    if not variant:
        raise ValueError("Unsupported image model variant")
    access = repo_access(family["access_repo"], family.get("access_file") or "")
    return {
        "family": {
            "id": family["id"], "name": family["name"], "family": family["family"],
            "summary": family["summary"], "gated": bool(family.get("gated")),
            "license": family.get("license") or "", "access_repo": family["access_repo"],
        },
        "variant": variant,
        "access": access,
        "ready_model_id": variant["image_model"],
        "requirements": [
            {
                "repo": item["repo"], "file": item["file"], "category": item["category"],
                "destination": item["destination"], "role": item.get("role") or item["category"],
                "required": bool(item.get("required", True)), "approx_bytes": int(item.get("approx_bytes") or 0),
            }
            for item in variant.get("components") or []
        ],
    }


def _comfy_instance(node_name: str) -> tuple[str, dict[str, Any]] | tuple[None, None]:
    cfg = load_config()
    reg = Registry()
    for key, rec in reg.state.get("installations", {}).items():
        if not isinstance(rec, dict) or not is_comfyui_record(rec):
            continue
        if record_node(rec, cfg) == node_name and rec.get("endpoint"):
            return key, rec
    return None, None


def _ensure_comfy_runtime(node_name: str, *, replace: bool = False, report=None) -> tuple[str, dict[str, Any]]:
    key, rec = _comfy_instance(node_name)
    if rec:
        ok, _ = comfy_health(rec["endpoint"], timeout=4)
        if ok:
            return key, rec
        if report:
            report("runtime", 12, f"Starting existing ComfyUI service on {node_name}")
        try:
            WorkloadManager(load_config(), Registry()).control(key, "start")
        except Exception:
            pass
        deadline = time.time() + 120
        while time.time() < deadline:
            ok, _ = comfy_health(rec["endpoint"], timeout=4)
            if ok:
                return key, rec
            time.sleep(3)

    if report:
        report("runtime", 15, f"Preparing ComfyUI on {node_name}")
    cfg = load_config()
    manifest = Catalog().workloads.get("nvidia-comfyui")
    if not manifest:
        raise RuntimeError("The NVIDIA ComfyUI workload manifest is unavailable")
    WorkloadManager(cfg, Registry()).install(manifest, node_name, replace=replace)
    key, rec = _comfy_instance(node_name)
    if not rec:
        raise RuntimeError("ComfyUI was installed but Command Center could not locate its service record")
    ok, detail = comfy_health(rec["endpoint"], timeout=8)
    if not ok:
        raise RuntimeError(f"ComfyUI did not become ready on {node_name}: {detail}")
    return key, rec


def install_family(
    node_name: str,
    family_id: str,
    variant_id: str = "",
    *,
    replace: bool = False,
    report=None,
) -> dict[str, Any]:
    plan_data = plan(family_id, variant_id)
    family = plan_data["family"]
    variant = plan_data["variant"]
    access = plan_data["access"]
    if not access.get("accessible"):
        raise RuntimeError(access.get("reason") or f"Hugging Face access is not authorized for {family['access_repo']}")

    _, rec = _ensure_comfy_runtime(node_name, replace=replace, report=report)
    components = variant.get("components") or []
    installed = []
    total = max(1, len(components))
    for index, item in enumerate(components, 1):
        if report:
            pct = 20 + int((index - 1) / total * 60)
            report("downloading", pct, f"Installing {item['destination']} on {node_name}")
        installed.append(install_asset(
            node_name,
            item["repo"],
            item["file"],
            item["category"],
            destination_name=item["destination"],
        ))

    # Force ComfyUI to re-enumerate model paths. The container name is stable for
    # both the NVIDIA and Qwen Image ComfyUI workloads.
    cfg = load_config()
    user = cfg["cluster"].get("ssh_user", "")
    node_data = next((n for n in cfg["cluster"].get("nodes", []) if n.get("name") == node_name), None)
    if not node_data:
        raise RuntimeError(f"Unknown Spark {node_name}")
    from .executor import Node
    node = Node.from_dict(node_data, user)
    if report:
        report("refreshing", 84, f"Refreshing ComfyUI model inventory on {node_name}")
    Executor(node).command("docker restart comfyui >/dev/null 2>&1 || true", timeout=120)
    try:
        from .comfy_api import _OPTIONS_CACHE
        _OPTIONS_CACHE.clear()
    except Exception:
        pass

    endpoint = str(rec.get("endpoint") or "")
    deadline = time.time() + 180
    last_error = ""
    options = None
    while time.time() < deadline:
        try:
            ok, detail = comfy_health(endpoint, timeout=5)
            if ok:
                options = comfy_runtime_options(endpoint, timeout=10, force=True)
                available = {str(row.get("id") or "") for row in options.get("image_models") or [] if isinstance(row, dict)}
                family_runtime_ready = True
                if family.get("family") == "flux":
                    family_runtime_ready = bool((options.get("features") or {}).get("flux_text_to_image"))
                elif str(family.get("family") or "").startswith("flux2"):
                    family_runtime_ready = bool((options.get("features") or {}).get("flux2_text_to_image"))
                if variant["image_model"] in available and family_runtime_ready:
                    break
                if variant["image_model"] not in available:
                    last_error = f"ComfyUI is running but {variant['image_model']} is not listed yet"
                else:
                    last_error = f"ComfyUI sees the model but the required {family.get('family')} execution nodes are not available"
            else:
                last_error = detail
        except Exception as exc:
            last_error = str(exc)
        time.sleep(4)
    else:
        raise RuntimeError(
            f"{family['name']} files were downloaded, but Image Studio readiness verification failed on {node_name}: {last_error}"
        )

    if report:
        report("ready", 96, f"{family['name']} is verified in Image Studio on {node_name}")
    return {
        "family": family["id"],
        "name": family["name"],
        "variant": variant["id"],
        "node": node_name,
        "endpoint": endpoint,
        "image_model": variant["image_model"],
        "studio_defaults": variant.get("studio_defaults") or {},
        "components": installed,
        "ready": True,
    }
