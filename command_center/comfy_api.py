from __future__ import annotations

import base64
import mimetypes
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable
from urllib.parse import urlencode

import requests

QWEN_DIFFUSION = "qwen_image_2.1_int8_convrot.safetensors"
QWEN_TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
QWEN_VAE = "qwen_image_2.1_vae_bf16.safetensors"
FLUX2_DIFFUSION_DEFAULT = "flux2_dev_fp8mixed.safetensors"
FLUX2_TEXT_ENCODER_DEFAULT = "mistral_3_small_flux2_fp8.safetensors"
FLUX2_VAE_DEFAULT = "flux2-vae.safetensors"
REQUIRED_NODES = {
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "TextEncodeQwenImage21",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
}
EDITOR_NODES = {
    "LoadImage",
    "LoadImageMask",
    "VAEEncode",
    "VAEEncodeForInpaint",
    "ImagePadForOutpaint",
    "ImageScale",
    "ImageScaleBy",
}

_OPTIONS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def is_comfyui_record(record: dict[str, Any] | None) -> bool:
    if not isinstance(record, dict):
        return False
    workload = str(record.get("workload_id") or "")
    endpoint = str(record.get("endpoint") or "")
    containers = record.get("containers") or []
    return (
        workload == "qwen-image21-comfyui"
        or any(isinstance(c, dict) and c.get("name") == "comfyui" for c in containers)
        or endpoint.rstrip("/").endswith(":8188")
    )


def _root(endpoint: str) -> str:
    endpoint = str(endpoint or "").strip().rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    if not endpoint:
        raise ValueError("ComfyUI endpoint is empty")
    return endpoint


def _specific_object_info(endpoint: str, node: str, *, timeout: float = 4.0) -> dict[str, Any]:
    response = requests.get(_root(endpoint) + "/object_info/" + node, timeout=timeout)
    if response.status_code >= 400:
        return {}
    try:
        data = response.json()
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    value = data.get(node)
    return value if isinstance(value, dict) else {}


def _combo_options(info: dict[str, Any], field: str) -> list[str]:
    try:
        spec = info["input"]["required"][field]
    except Exception:
        return []
    if isinstance(spec, (list, tuple)) and spec:
        values = spec[0]
        if isinstance(values, (list, tuple)):
            return [str(x) for x in values]
    return []


def runtime_options(endpoint: str, *, timeout: float = 4.0, force: bool = False) -> dict[str, Any]:
    """Discover editor/sampler options from the actual ComfyUI instance.

    This keeps the dashboard from hard-coding sampler names or advertising an
    upscaler/LoRA that is not installed on the selected Spark.
    """
    root = _root(endpoint)
    cached = _OPTIONS_CACHE.get(root)
    if cached and not force and time.time() - cached[0] < 30:
        return cached[1]

    nodes = [
        "KSampler", "TextEncodeQwenImage21", "LoadImage", "LoadImageMask",
        "VAEEncode", "VAEEncodeForInpaint", "ImagePadForOutpaint",
        "ImageScale", "ImageScaleBy", "ImageSharpen", "VAEDecodeTiled",
        "LoraLoaderModelOnly", "LoraLoader", "CheckpointLoaderSimple", "VAELoader",
        "UpscaleModelLoader", "ImageUpscaleWithModel", "FluxGuidance", "EmptySD3LatentImage",
        "UNETLoader", "CLIPLoader", "CLIPTextEncode", "EmptyFlux2LatentImage", "Flux2Scheduler",
        "RandomNoise", "BasicGuider", "CFGGuider", "KSamplerSelect", "SamplerCustomAdvanced", "ReferenceLatent",
        "VAEDecode", "SaveImage",
        "ImageScaleToTotalPixels",
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        infos = dict(zip(nodes, pool.map(lambda n: _specific_object_info(root, n, timeout=timeout), nodes)))

    sampler = infos.get("KSampler") or {}
    lora_model = infos.get("LoraLoaderModelOnly") or {}
    lora_checkpoint = infos.get("LoraLoader") or {}
    checkpoint = infos.get("CheckpointLoaderSimple") or {}
    unet = infos.get("UNETLoader") or {}
    clip_loader = infos.get("CLIPLoader") or {}
    vae = infos.get("VAELoader") or {}
    upscale = infos.get("UpscaleModelLoader") or {}
    checkpoints = _combo_options(checkpoint, "ckpt_name")
    diffusion_models = _combo_options(unet, "unet_name")
    text_encoders = _combo_options(clip_loader, "clip_name")
    loras = list(dict.fromkeys(_combo_options(lora_checkpoint, "lora_name") + _combo_options(lora_model, "lora_name")))
    vaes = _combo_options(vae, "vae_name")
    qwen_ready = bool(infos.get("TextEncodeQwenImage21") and sampler)
    image_models = []
    if qwen_ready:
        image_models.append({"id": "qwen-image-2.1", "name": "Qwen-Image-2.1", "type": "qwen21", "dashboard": True})
    flux_runtime = bool(infos.get("FluxGuidance") and infos.get("EmptySD3LatentImage"))

    # A .safetensors extension does not tell us that a file is a complete checkpoint.
    # Hide obvious support components from the primary engine list even if they were
    # accidentally copied into models/checkpoints by an older installer.
    def primary_checkpoint(name: str) -> bool:
        low = str(name or "").lower().replace("\\", "/")
        base = low.rsplit("/", 1)[-1]
        if base in {"ae.safetensors", "flux2-vae.safetensors", "autoencoder.safetensors"}:
            return False
        if any(token in base for token in ("_vae", "-vae", "text_encoder", "text-encoder", "mistral_3_small_flux2", "t5xxl", "clip_vision")):
            return False
        return True

    for name in checkpoints:
        if not primary_checkpoint(name):
            continue
        low = name.lower()
        is_flux = ("flux1" in low or "flux.1" in low) and flux_runtime
        image_models.append({
            "id": f"checkpoint:{name}",
            "name": name,
            "type": "flux_checkpoint" if is_flux else "checkpoint",
            "dashboard": True,
            "family": "flux" if is_flux else "checkpoint",
            "defaults": ({"steps": 4 if "schnell" in low else 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"} if is_flux else {}),
        })

    flux2_core_nodes = all(bool(infos.get(n)) for n in (
        "UNETLoader", "CLIPLoader", "CLIPTextEncode", "VAELoader",
        "EmptyFlux2LatentImage", "Flux2Scheduler", "RandomNoise",
        "KSamplerSelect", "SamplerCustomAdvanced", "VAEDecode", "SaveImage",
    ))
    flux2_dev_nodes = bool(flux2_core_nodes and infos.get("FluxGuidance") and infos.get("BasicGuider"))
    flux2_klein_nodes = bool(flux2_core_nodes and infos.get("CFGGuider"))
    flux2_diffusions = [
        x for x in diffusion_models
        if any(token in x.lower() for token in ("flux2", "flux_2", "flux.2", "flux-2"))
    ]
    flux2_vaes = [x for x in vaes if "flux2" in x.lower() or x.lower() in {"ae.safetensors", "full_encoder_small_decoder.safetensors"}]

    def flux2_encoder_for(diffusion_name: str) -> str:
        low = diffusion_name.lower()
        if "klein" in low:
            wanted = "qwen_3_8b" if "9b" in low else "qwen_3_4b"
            hit = next((x for x in text_encoders if wanted in x.lower()), "")
            if hit:
                return hit
        return next((x for x in text_encoders if "mistral_3_small" in x.lower() and "flux2" in x.lower()), "")

    flux2_ready_rows = []
    if flux2_core_nodes and flux2_diffusions and flux2_vaes:
        for name in flux2_diffusions:
            low = name.lower()
            is_klein = "klein" in low
            if is_klein and not flux2_klein_nodes:
                continue
            if not is_klein and not flux2_dev_nodes:
                continue
            encoder = flux2_encoder_for(name)
            if not encoder:
                continue
            if is_klein:
                is_base = "base" in low
                size = "9B" if "9b" in low else "4B"
                display = f"Flux 2 Klein {size}{' Base' if is_base else ''}"
                defaults = {
                    "steps": 20 if is_base else 4,
                    "cfg": 5.0 if is_base else 1.0,
                    "sampler_name": "euler",
                    "scheduler": "flux2",
                    "flux_guidance": 5.0 if is_base else 1.0,
                }
                family = "flux2-klein"
            else:
                display = "Flux 2 Dev" if "dev" in low else name
                defaults = {"steps": 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "flux2", "flux_guidance": 4.0}
                family = "flux2"
            row = {
                "id": f"flux2:{name}",
                "name": display,
                "type": "flux2",
                "dashboard": True,
                "family": family,
                "components": {
                    "diffusion_model": name,
                    "text_encoder": encoder,
                    "vae": flux2_vaes[0],
                },
                "defaults": defaults,
            }
            image_models.append(row)
            flux2_ready_rows.append(row)
    result = {
        "samplers": _combo_options(sampler, "sampler_name") or ["euler"],
        "schedulers": _combo_options(sampler, "scheduler") or ["simple"],
        "loras": loras,
        "vaes": vaes,
        "checkpoints": [x for x in checkpoints if primary_checkpoint(x)],
        "diffusion_models": diffusion_models,
        "text_encoders": text_encoders,
        "image_models": image_models,
        "upscale_models": _combo_options(upscale, "model_name"),
        "features": {
            "text_to_image": bool((qwen_ready and sampler) or checkpoints or flux2_ready_rows),
            "image_edit": bool((qwen_ready and infos.get("LoadImage")) or (flux2_ready_rows and infos.get("ReferenceLatent") and infos.get("VAEEncode") and infos.get("LoadImage"))),
            "checkpoint_text_to_image": bool(checkpoints and sampler),
            "flux_text_to_image": bool(flux_runtime and any(primary_checkpoint(x) for x in checkpoints) and sampler),
            "flux2_text_to_image": bool(flux2_ready_rows),
            "flux2_reference_edit": bool(flux2_ready_rows and infos.get("ReferenceLatent") and infos.get("VAEEncode") and infos.get("LoadImage")),
            "classic_img2img": bool(infos.get("VAEEncode") and infos.get("LoadImage")),
            "inpaint": bool(infos.get("VAEEncodeForInpaint") and infos.get("LoadImageMask")),
            "outpaint": bool(infos.get("ImagePadForOutpaint") and infos.get("VAEEncodeForInpaint")),
            "core_upscale": bool(infos.get("ImageScaleBy") or infos.get("ImageScale")),
            "model_upscale": bool(infos.get("UpscaleModelLoader") and infos.get("ImageUpscaleWithModel") and _combo_options(upscale, "model_name")),
            "sharpen": bool(infos.get("ImageSharpen")),
            "tiled_vae": bool(infos.get("VAEDecodeTiled")),
            "lora": bool(loras and (infos.get("LoraLoaderModelOnly") or infos.get("LoraLoader"))),
            "checkpoint_lora": bool(loras and infos.get("LoraLoader")),
            "vae_override": bool(vaes),
        },
    }
    _OPTIONS_CACHE[root] = (time.time(), result)
    return result


def health(endpoint: str, *, timeout: float = 3.0) -> tuple[bool, str]:
    """Verify a ComfyUI image service is reachable and can render an image workflow."""
    root = _root(endpoint)
    try:
        qwen = requests.get(root + "/object_info/TextEncodeQwenImage21", timeout=timeout)
        qwen_ok = qwen.status_code < 400 and "TextEncodeQwenImage21" in (qwen.json() if qwen.content else {})
        checkpoint_ok = False
        flux2_ok = False
        if not qwen_ok:
            checkpoint = requests.get(root + "/object_info/CheckpointLoaderSimple", timeout=timeout)
            checkpoint_ok = checkpoint.status_code < 400 and "CheckpointLoaderSimple" in (checkpoint.json() if checkpoint.content else {})
            unet = requests.get(root + "/object_info/UNETLoader", timeout=timeout)
            latent = requests.get(root + "/object_info/EmptyFlux2LatentImage", timeout=timeout)
            flux2_ok = (
                unet.status_code < 400 and "UNETLoader" in (unet.json() if unet.content else {})
                and latent.status_code < 400 and "EmptyFlux2LatentImage" in (latent.json() if latent.content else {})
            )
        save = requests.get(root + "/object_info/SaveImage", timeout=timeout)
        if save.status_code >= 400 or "SaveImage" not in (save.json() if save.content else {}):
            return False, "SaveImage is not registered"
        if not (qwen_ok or checkpoint_ok or flux2_ok):
            return False, "No supported Qwen, checkpoint, or FLUX.2 loading path is registered"
        runtime = "Qwen-Image" if qwen_ok else ("FLUX.2" if flux2_ok else "checkpoint")
        return True, "ComfyUI image runtime available: " + runtime
    except Exception as exc:
        return False, str(exc)


def parse_size(value: str | None) -> tuple[int, int]:
    raw = str(value or "1024x1024").lower().replace(" ", "")
    match = __import__("re").fullmatch(r"(\d+)x(\d+)", raw)
    if not match:
        raise ValueError("size must use WIDTHxHEIGHT, for example 1024x1024")
    width, height = int(match.group(1)), int(match.group(2))
    if not (256 <= width <= 2048 and 256 <= height <= 2048):
        raise ValueError("Qwen-Image size must be between 256 and 2048 pixels per side")
    if width % 32 or height % 32:
        raise ValueError("Qwen-Image width and height must be multiples of 32")
    return width, height


def _seed(value: int | None) -> int:
    if value is None or int(value) < 0:
        return random.SystemRandom().randrange(0, 2**63 - 1)
    return int(value)


def _clip(value: Any, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _base_qwen_graph(*, lora_name: str = "", lora_strength: float = 1.0) -> tuple[dict[str, Any], list[Any], list[Any], list[Any]]:
    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": QWEN_DIFFUSION, "weight_dtype": "default",
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": QWEN_TEXT_ENCODER, "type": "qwen_image", "device": "default",
        }},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": QWEN_VAE}},
    }
    model_ref: list[Any] = ["1", 0]
    if str(lora_name or "").strip():
        graph["9"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model_ref,
            "lora_name": str(lora_name),
            "strength_model": _clip(lora_strength, 1.0, -4.0, 4.0),
        }}
        model_ref = ["9", 0]
    return graph, model_ref, ["2", 0], ["3", 0]


def _decode_node(samples_ref: list[Any], vae_ref: list[Any], *, tiled_vae: bool = False, node_id: str = "7") -> dict[str, Any]:
    if tiled_vae:
        return {node_id: {"class_type": "VAEDecodeTiled", "inputs": {
            "samples": samples_ref, "vae": vae_ref,
            "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8,
        }}}
    return {node_id: {"class_type": "VAEDecode", "inputs": {"samples": samples_ref, "vae": vae_ref}}}


def _optional_sharpen(graph: dict[str, Any], image_ref: list[Any], *, enabled: bool, amount: float, node_id: str) -> list[Any]:
    if not enabled:
        return image_ref
    graph[node_id] = {"class_type": "ImageSharpen", "inputs": {
        "image": image_ref,
        "sharpen_radius": 1,
        "sigma": 1.0,
        "alpha": _clip(amount, 0.8, 0.0, 5.0),
    }}
    return [node_id, 0]


def build_qwen21_prompt(
    prompt: str,
    *,
    size: str = "1024x1024",
    negative_prompt: str = "",
    steps: int = 25,
    cfg: float = 1.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    batch_size: int = 1,
    filename_prefix: str = "DGXCC_Qwen_Image_2_1",
    lora_name: str = "",
    lora_strength: float = 1.0,
    hires_fix: bool = False,
    hires_scale: float = 1.5,
    hires_steps: int = 12,
    hires_denoise: float = 0.35,
    hires_upscaler: str = "lanczos",
    tiled_vae: bool = False,
    sharpen: bool = False,
    sharpen_amount: float = 0.8,
) -> dict[str, Any]:
    if not str(prompt).strip():
        raise ValueError("prompt is required")
    width, height = parse_size(size)
    steps = max(1, min(int(steps), 100))
    cfg = _clip(cfg, 1.0, 0.0, 30.0)
    batch_size = max(1, min(int(batch_size), 4))
    seed_value = _seed(seed)
    resolution = max(width, height)

    graph, model_ref, clip_ref, vae_ref = _base_qwen_graph(lora_name=lora_name, lora_strength=lora_strength)
    graph.update({
        "4": {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": clip_ref,
            "prompt": str(prompt),
            "negative_prompt": str(negative_prompt or ""),
            "resolution": resolution,
        }},
        "5": {"class_type": "EmptyLatentImage", "inputs": {
            "width": width, "height": height, "batch_size": batch_size,
        }},
        "6": {"class_type": "KSampler", "inputs": {
            "model": model_ref,
            "positive": ["4", 0],
            "negative": ["4", 1],
            "latent_image": ["5", 0],
            "seed": seed_value,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": str(sampler_name),
            "scheduler": str(scheduler),
            "denoise": 1.0,
        }},
    })

    final_samples: list[Any] = ["6", 0]
    decode_id = "7"
    save_id = "8"
    if hires_fix:
        graph.update(_decode_node(final_samples, vae_ref, tiled_vae=tiled_vae, node_id="10"))
        graph["11"] = {"class_type": "ImageScaleBy", "inputs": {
            "image": ["10", 0],
            "upscale_method": str(hires_upscaler or "lanczos"),
            "scale_by": _clip(hires_scale, 1.5, 1.0, 4.0),
        }}
        graph["12"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["11", 0], "vae": vae_ref}}
        graph["13"] = {"class_type": "KSampler", "inputs": {
            "model": model_ref,
            "positive": ["4", 0],
            "negative": ["4", 1],
            "latent_image": ["12", 0],
            "seed": seed_value,
            "steps": max(1, min(int(hires_steps), 100)),
            "cfg": cfg,
            "sampler_name": str(sampler_name),
            "scheduler": str(scheduler),
            "denoise": _clip(hires_denoise, 0.35, 0.0, 1.0),
        }}
        final_samples = ["13", 0]
        decode_id = "14"
        save_id = "16"

    graph.update(_decode_node(final_samples, vae_ref, tiled_vae=tiled_vae, node_id=decode_id))
    image_ref: list[Any] = [decode_id, 0]
    image_ref = _optional_sharpen(graph, image_ref, enabled=bool(sharpen), amount=sharpen_amount, node_id="15" if hires_fix else "10")
    graph[save_id] = {"class_type": "SaveImage", "inputs": {
        "images": image_ref, "filename_prefix": str(filename_prefix),
    }}
    return graph


def _reference_inputs(graph: dict[str, Any], filenames: list[str], start_id: int = 20) -> tuple[dict[str, Any], list[Any]]:
    inputs: dict[str, Any] = {}
    refs: list[Any] = []
    for index, filename in enumerate(filenames[:16], 1):
        node_id = str(start_id + index - 1)
        graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": str(filename)}}
        inputs[f"images.image_{index}"] = [node_id, 0]
        refs.append([node_id, 0])
    return inputs, refs


def build_qwen21_edit_prompt(
    prompt: str,
    source_image: str,
    *,
    reference_images: list[str] | None = None,
    negative_prompt: str = "",
    resolution: int = 1024,
    steps: int = 25,
    cfg: float = 1.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    batch_size: int = 1,
    edit_mode: str = "instruction",
    denoise: float = 0.65,
    resize_size: str = "",
    resize_mode: str = "original",
    filename_prefix: str = "DGXCC_Qwen_Image_2_1_Edit",
    lora_name: str = "",
    lora_strength: float = 1.0,
    tiled_vae: bool = False,
) -> dict[str, Any]:
    if not str(prompt).strip():
        raise ValueError("prompt is required for image editing")
    if not source_image:
        raise ValueError("source_image is required")
    graph, model_ref, clip_ref, vae_ref = _base_qwen_graph(lora_name=lora_name, lora_strength=lora_strength)
    graph["4"] = {"class_type": "LoadImage", "inputs": {"image": str(source_image)}}
    source_ref: list[Any] = ["4", 0]
    if resize_size and resize_mode != "original":
        width, height = parse_size(resize_size)
        graph["10"] = {"class_type": "ImageScale", "inputs": {
            "image": source_ref,
            "upscale_method": "lanczos",
            "width": width,
            "height": height,
            "crop": "center" if resize_mode == "crop" else "disabled",
        }}
        source_ref = ["10", 0]

    images = [source_image] + list(reference_images or [])
    ref_inputs = {"images.image_1": source_ref}
    # Extra reference images begin at image_2.
    for index, filename in enumerate(images[1:16], 2):
        node_id = str(20 + index - 2)
        graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": str(filename)}}
        ref_inputs[f"images.image_{index}"] = [node_id, 0]

    graph["5"] = {"class_type": "TextEncodeQwenImage21", "inputs": {
        "clip": clip_ref,
        "prompt": str(prompt),
        "negative_prompt": str(negative_prompt or ""),
        "vae": vae_ref,
        "resolution": max(0, min(int(resolution), 4096)),
        **ref_inputs,
    }}

    mode = str(edit_mode or "instruction")
    if mode == "classic":
        graph["11"] = {"class_type": "VAEEncode", "inputs": {"pixels": source_ref, "vae": vae_ref}}
        latent_ref: list[Any] = ["11", 0]
    else:
        latent_ref = ["5", 2]
    batch_size = max(1, min(int(batch_size), 4))
    if batch_size > 1:
        graph["12"] = {"class_type": "RepeatLatentBatch", "inputs": {"samples": latent_ref, "amount": batch_size}}
        latent_ref = ["12", 0]

    graph["6"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref,
        "positive": ["5", 0],
        "negative": ["5", 1],
        "latent_image": latent_ref,
        "seed": _seed(seed),
        "steps": max(1, min(int(steps), 100)),
        "cfg": _clip(cfg, 1.0, 0.0, 30.0),
        "sampler_name": str(sampler_name),
        "scheduler": str(scheduler),
        "denoise": _clip(denoise, 0.65, 0.0, 1.0) if mode == "classic" else 1.0,
    }}
    graph.update(_decode_node(["6", 0], vae_ref, tiled_vae=tiled_vae, node_id="7"))
    graph["8"] = {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": str(filename_prefix)}}
    return graph


def build_qwen21_inpaint_prompt(
    prompt: str,
    source_image: str,
    mask_image: str,
    *,
    negative_prompt: str = "",
    steps: int = 30,
    cfg: float = 1.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    denoise: float = 0.9,
    grow_mask_by: int = 8,
    resolution: int = 1024,
    filename_prefix: str = "DGXCC_Qwen_Image_2_1_Inpaint",
    tiled_vae: bool = False,
) -> dict[str, Any]:
    if not str(prompt).strip():
        raise ValueError("prompt is required for inpainting")
    if not source_image or not mask_image:
        raise ValueError("source image and mask are required for inpainting")
    graph, model_ref, clip_ref, vae_ref = _base_qwen_graph()
    graph["4"] = {"class_type": "LoadImage", "inputs": {"image": str(source_image)}}
    graph["5"] = {"class_type": "LoadImageMask", "inputs": {"image": str(mask_image), "channel": "red"}}
    graph["6"] = {"class_type": "TextEncodeQwenImage21", "inputs": {
        "clip": clip_ref,
        "prompt": str(prompt),
        "negative_prompt": str(negative_prompt or ""),
        "vae": vae_ref,
        "resolution": max(0, min(int(resolution), 4096)),
        "images.image_1": ["4", 0],
    }}
    graph["7"] = {"class_type": "VAEEncodeForInpaint", "inputs": {
        "pixels": ["4", 0], "vae": vae_ref, "mask": ["5", 0],
        "grow_mask_by": max(0, min(int(grow_mask_by), 64)),
    }}
    graph["8"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref,
        "positive": ["6", 0], "negative": ["6", 1], "latent_image": ["7", 0],
        "seed": _seed(seed), "steps": max(1, min(int(steps), 100)),
        "cfg": _clip(cfg, 1.0, 0.0, 30.0),
        "sampler_name": str(sampler_name), "scheduler": str(scheduler),
        "denoise": _clip(denoise, 0.9, 0.0, 1.0),
    }}
    graph.update(_decode_node(["8", 0], vae_ref, tiled_vae=tiled_vae, node_id="9"))
    graph["10"] = {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": str(filename_prefix)}}
    return graph


def build_qwen21_outpaint_prompt(
    prompt: str,
    source_image: str,
    *,
    negative_prompt: str = "",
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
    feathering: int = 64,
    steps: int = 30,
    cfg: float = 1.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    denoise: float = 0.95,
    resolution: int = 1024,
    filename_prefix: str = "DGXCC_Qwen_Image_2_1_Outpaint",
    tiled_vae: bool = False,
) -> dict[str, Any]:
    if not str(prompt).strip():
        raise ValueError("prompt is required for outpainting")
    if not source_image:
        raise ValueError("source image is required for outpainting")
    pads = [max(0, min(int(v), 2048)) for v in (left, top, right, bottom)]
    if not any(pads):
        raise ValueError("At least one outpaint padding value must be greater than zero")
    graph, model_ref, clip_ref, vae_ref = _base_qwen_graph()
    graph["4"] = {"class_type": "LoadImage", "inputs": {"image": str(source_image)}}
    graph["5"] = {"class_type": "ImagePadForOutpaint", "inputs": {
        "image": ["4", 0], "left": pads[0], "top": pads[1], "right": pads[2], "bottom": pads[3],
        "feathering": max(0, min(int(feathering), 512)),
    }}
    graph["6"] = {"class_type": "TextEncodeQwenImage21", "inputs": {
        "clip": clip_ref, "prompt": str(prompt), "negative_prompt": str(negative_prompt or ""),
        "vae": vae_ref, "resolution": max(0, min(int(resolution), 4096)),
        "images.image_1": ["5", 0],
    }}
    graph["7"] = {"class_type": "VAEEncodeForInpaint", "inputs": {
        "pixels": ["5", 0], "vae": vae_ref, "mask": ["5", 1], "grow_mask_by": 8,
    }}
    graph["8"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["6", 0], "negative": ["6", 1], "latent_image": ["7", 0],
        "seed": _seed(seed), "steps": max(1, min(int(steps), 100)),
        "cfg": _clip(cfg, 1.0, 0.0, 30.0), "sampler_name": str(sampler_name), "scheduler": str(scheduler),
        "denoise": _clip(denoise, 0.95, 0.0, 1.0),
    }}
    graph.update(_decode_node(["8", 0], vae_ref, tiled_vae=tiled_vae, node_id="9"))
    graph["10"] = {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": str(filename_prefix)}}
    return graph


def build_upscale_prompt(
    source_image: str,
    *,
    scale_by: float = 2.0,
    method: str = "lanczos",
    target_size: str = "",
    upscale_model: str = "",
    sharpen: bool = False,
    sharpen_amount: float = 0.8,
    filename_prefix: str = "DGXCC_Upscale",
) -> dict[str, Any]:
    if not source_image:
        raise ValueError("source image is required")
    graph: dict[str, Any] = {
        "1": {"class_type": "LoadImage", "inputs": {"image": str(source_image)}},
    }
    if str(upscale_model or "").strip():
        graph["2"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": str(upscale_model)}}
        graph["3"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}}
        image_ref: list[Any] = ["3", 0]
        next_id = 4
    elif str(target_size or "").strip():
        width, height = parse_size(target_size)
        graph["2"] = {"class_type": "ImageScale", "inputs": {
            "image": ["1", 0], "upscale_method": str(method or "lanczos"),
            "width": width, "height": height, "crop": "disabled",
        }}
        image_ref = ["2", 0]
        next_id = 3
    else:
        graph["2"] = {"class_type": "ImageScaleBy", "inputs": {
            "image": ["1", 0], "upscale_method": str(method or "lanczos"),
            "scale_by": _clip(scale_by, 2.0, 0.1, 8.0),
        }}
        image_ref = ["2", 0]
        next_id = 3
    image_ref = _optional_sharpen(graph, image_ref, enabled=bool(sharpen), amount=sharpen_amount, node_id=str(next_id))
    if sharpen:
        next_id += 1
    graph[str(next_id)] = {"class_type": "SaveImage", "inputs": {"images": image_ref, "filename_prefix": str(filename_prefix)}}
    return graph




def _base_checkpoint_graph(checkpoint_name: str, *, lora_name: str = "", lora_strength: float = 1.0, vae_name: str = "") -> tuple[dict[str, Any], list[Any], list[Any], list[Any]]:
    if not str(checkpoint_name or "").strip():
        raise ValueError("A checkpoint model must be selected")
    graph: dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": str(checkpoint_name)}},
    }
    model_ref: list[Any] = ["1", 0]
    clip_ref: list[Any] = ["1", 1]
    vae_ref: list[Any] = ["1", 2]
    if str(lora_name or "").strip():
        graph["2"] = {"class_type": "LoraLoader", "inputs": {
            "model": model_ref,
            "clip": clip_ref,
            "lora_name": str(lora_name),
            "strength_model": _clip(lora_strength, 1.0, -4.0, 4.0),
            "strength_clip": _clip(lora_strength, 1.0, -4.0, 4.0),
        }}
        model_ref = ["2", 0]
        clip_ref = ["2", 1]
    if str(vae_name or "").strip():
        graph["3"] = {"class_type": "VAELoader", "inputs": {"vae_name": str(vae_name)}}
        vae_ref = ["3", 0]
    return graph, model_ref, clip_ref, vae_ref


def _checkpoint_conditioning(graph: dict[str, Any], clip_ref: list[Any], prompt: str, negative_prompt: str, *, pos_id: str = "4", neg_id: str = "5") -> tuple[list[Any], list[Any]]:
    graph[pos_id] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(prompt), "clip": clip_ref}}
    graph[neg_id] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(negative_prompt or ""), "clip": clip_ref}}
    return [pos_id, 0], [neg_id, 0]


def build_flux_checkpoint_prompt(
    prompt: str,
    checkpoint_name: str,
    *,
    size: str = "1024x1024",
    negative_prompt: str = "",
    steps: int = 20,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    batch_size: int = 1,
    lora_name: str = "",
    lora_strength: float = 1.0,
    vae_name: str = "",
    tiled_vae: bool = False,
    flux_guidance: float = 3.5,
    sharpen: bool = False,
    sharpen_amount: float = 0.8,
    filename_prefix: str = "DGXCC_FLUX",
) -> dict[str, Any]:
    """Build a native ComfyUI FLUX.1 checkpoint graph.

    FLUX uses its own guidance node and an SD3-style latent. KSampler CFG remains
    at 1.0 while FluxGuidance controls prompt guidance.
    """
    if not str(prompt or "").strip():
        raise ValueError("prompt is required")
    width, height = parse_size(size)
    graph, model_ref, clip_ref, vae_ref = _base_checkpoint_graph(
        checkpoint_name, lora_name=lora_name, lora_strength=lora_strength, vae_name=vae_name
    )
    graph["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(prompt), "clip": clip_ref}}
    graph["5"] = {"class_type": "FluxGuidance", "inputs": {
        "conditioning": ["4", 0], "guidance": _clip(flux_guidance, 3.5, 0.0, 20.0),
    }}
    # KSampler still requires negative conditioning. FLUX normally samples at CFG=1;
    # an empty conditioning keeps the graph compatible without pretending classic
    # negative prompting has the same effect as SD/SDXL.
    graph["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(negative_prompt or ""), "clip": clip_ref}}
    graph["7"] = {"class_type": "EmptySD3LatentImage", "inputs": {
        "width": width, "height": height, "batch_size": max(1, min(int(batch_size), 4)),
    }}
    graph["8"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
        "seed": _seed(seed), "steps": max(1, min(int(steps), 100)), "cfg": 1.0,
        "sampler_name": str(sampler_name or "euler"), "scheduler": str(scheduler or "simple"), "denoise": 1.0,
    }}
    graph.update(_decode_node(["8", 0], vae_ref, tiled_vae=tiled_vae, node_id="9"))
    image_ref: list[Any] = ["9", 0]
    image_ref = _optional_sharpen(graph, image_ref, enabled=bool(sharpen), amount=sharpen_amount, node_id="10")
    graph["11"] = {"class_type": "SaveImage", "inputs": {"images": image_ref, "filename_prefix": str(filename_prefix)}}
    return graph


def build_flux2_prompt(
    prompt: str,
    diffusion_model: str = FLUX2_DIFFUSION_DEFAULT,
    *,
    text_encoder: str = FLUX2_TEXT_ENCODER_DEFAULT,
    vae_name: str = FLUX2_VAE_DEFAULT,
    size: str = "1024x1024",
    negative_prompt: str = "",
    steps: int = 20,
    cfg: float = 1.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    batch_size: int = 1,
    flux_guidance: float = 4.0,
    reference_images: list[str] | None = None,
    reference_megapixels: float = 1.0,
    sharpen: bool = False,
    sharpen_amount: float = 0.8,
    filename_prefix: str = "DGXCC_Flux2",
) -> dict[str, Any]:
    """Build a native split-component FLUX.2 graph for current ComfyUI.

    FLUX.2 model families are component-based: diffusion weights, a matching
    text encoder, and a VAE are loaded independently. FLUX.2 Dev uses the
    FluxGuidance/BasicGuider path, while FLUX.2 Klein follows ComfyUI's current
    CFGGuider graph with Qwen 3 text encoding. Reference images are attached to
    the conditioning through ReferenceLatent.
    """
    if not str(prompt or "").strip():
        raise ValueError("prompt is required")
    width, height = parse_size(size)
    is_klein = "klein" in str(diffusion_model or "").lower()
    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": str(diffusion_model), "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": str(text_encoder), "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": str(vae_name)}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": str(prompt), "clip": ["2", 0]}},
    }
    positive: list[Any] = ["4", 0]
    negative: list[Any] | None = None
    if is_klein:
        graph["15"] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(negative_prompt or ""), "clip": ["2", 0]}}
        negative = ["15", 0]

    next_id = 20
    for remote_name in list(reference_images or [])[:10]:
        if is_klein:
            load_id, scale_id, encode_id, pos_ref_id, neg_ref_id = map(str, range(next_id, next_id + 5))
        else:
            load_id, scale_id, encode_id, pos_ref_id = map(str, range(next_id, next_id + 4))
            neg_ref_id = ""
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": str(remote_name)}}
        graph[scale_id] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
            "image": [load_id, 0], "upscale_method": "lanczos", "megapixels": _clip(reference_megapixels, 1.0, 0.01, 16.0), "resolution_steps": 1,
        }}
        graph[encode_id] = {"class_type": "VAEEncode", "inputs": {"pixels": [scale_id, 0], "vae": ["3", 0]}}
        graph[pos_ref_id] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": positive, "latent": [encode_id, 0]}}
        positive = [pos_ref_id, 0]
        if is_klein and negative is not None:
            graph[neg_ref_id] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": negative, "latent": [encode_id, 0]}}
            negative = [neg_ref_id, 0]
            next_id += 5
        else:
            next_id += 4

    if is_klein:
        graph["5"] = {"class_type": "CFGGuider", "inputs": {
            "model": ["1", 0], "positive": positive, "negative": negative or ["15", 0],
            "cfg": _clip(cfg, 1.0, 0.0, 100.0),
        }}
    else:
        graph["16"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": positive, "guidance": _clip(flux_guidance, 4.0, 0.0, 100.0)}}
        graph["5"] = {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["16", 0]}}

    graph.update({
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": _seed(seed)}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": str(sampler_name or "euler")}},
        "9": {"class_type": "Flux2Scheduler", "inputs": {"steps": max(1, min(int(steps), 100)), "width": width, "height": height}},
        "10": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": max(1, min(int(batch_size), 4))}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["5", 0], "sampler": ["8", 0], "sigmas": ["9", 0], "latent_image": ["10", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
    })
    image_ref: list[Any] = ["12", 0]
    image_ref = _optional_sharpen(graph, image_ref, enabled=bool(sharpen), amount=sharpen_amount, node_id="13")
    graph["14"] = {"class_type": "SaveImage", "inputs": {"images": image_ref, "filename_prefix": str(filename_prefix)}}
    return graph


def build_checkpoint_prompt(
    prompt: str,
    checkpoint_name: str,
    *,
    size: str = "1024x1024",
    negative_prompt: str = "",
    steps: int = 25,
    cfg: float = 7.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "normal",
    batch_size: int = 1,
    lora_name: str = "",
    lora_strength: float = 1.0,
    vae_name: str = "",
    tiled_vae: bool = False,
    hires_fix: bool = False,
    hires_scale: float = 1.5,
    hires_steps: int = 12,
    hires_denoise: float = 0.35,
    hires_upscaler: str = "lanczos",
    sharpen: bool = False,
    sharpen_amount: float = 0.8,
    filename_prefix: str = "DGXCC_Checkpoint",
) -> dict[str, Any]:
    if not str(prompt or "").strip():
        raise ValueError("prompt is required")
    width, height = parse_size(size)
    graph, model_ref, clip_ref, vae_ref = _base_checkpoint_graph(
        checkpoint_name, lora_name=lora_name, lora_strength=lora_strength, vae_name=vae_name
    )
    positive, negative = _checkpoint_conditioning(graph, clip_ref, prompt, negative_prompt)
    graph["6"] = {"class_type": "EmptyLatentImage", "inputs": {
        "width": width, "height": height, "batch_size": max(1, min(int(batch_size), 4)),
    }}
    graph["7"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": positive, "negative": negative, "latent_image": ["6", 0],
        "seed": _seed(seed), "steps": max(1, min(int(steps), 100)), "cfg": _clip(cfg, 7.0, 0.0, 30.0),
        "sampler_name": str(sampler_name), "scheduler": str(scheduler), "denoise": 1.0,
    }}
    final_samples: list[Any] = ["7", 0]
    decode_id, save_id = "8", "9"
    if hires_fix:
        graph.update(_decode_node(final_samples, vae_ref, tiled_vae=tiled_vae, node_id="10"))
        graph["11"] = {"class_type": "ImageScaleBy", "inputs": {
            "image": ["10", 0], "upscale_method": str(hires_upscaler or "lanczos"),
            "scale_by": _clip(hires_scale, 1.5, 1.0, 4.0),
        }}
        graph["12"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["11", 0], "vae": vae_ref}}
        graph["13"] = {"class_type": "KSampler", "inputs": {
            "model": model_ref, "positive": positive, "negative": negative, "latent_image": ["12", 0],
            "seed": _seed(seed), "steps": max(1, min(int(hires_steps), 100)), "cfg": _clip(cfg, 7.0, 0.0, 30.0),
            "sampler_name": str(sampler_name), "scheduler": str(scheduler), "denoise": _clip(hires_denoise, 0.35, 0.0, 1.0),
        }}
        final_samples, decode_id, save_id = ["13", 0], "14", "16"
    graph.update(_decode_node(final_samples, vae_ref, tiled_vae=tiled_vae, node_id=decode_id))
    image_ref: list[Any] = [decode_id, 0]
    image_ref = _optional_sharpen(graph, image_ref, enabled=bool(sharpen), amount=sharpen_amount, node_id="15" if hires_fix else "10")
    graph[save_id] = {"class_type": "SaveImage", "inputs": {"images": image_ref, "filename_prefix": str(filename_prefix)}}
    return graph


def build_checkpoint_img2img_prompt(
    prompt: str,
    checkpoint_name: str,
    source_image: str,
    *,
    negative_prompt: str = "",
    steps: int = 25,
    cfg: float = 7.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "normal",
    denoise: float = 0.65,
    resize_size: str = "",
    resize_mode: str = "original",
    lora_name: str = "",
    lora_strength: float = 1.0,
    vae_name: str = "",
    tiled_vae: bool = False,
    filename_prefix: str = "DGXCC_Checkpoint_img2img",
) -> dict[str, Any]:
    graph, model_ref, clip_ref, vae_ref = _base_checkpoint_graph(checkpoint_name, lora_name=lora_name, lora_strength=lora_strength, vae_name=vae_name)
    positive, negative = _checkpoint_conditioning(graph, clip_ref, prompt, negative_prompt)
    graph["6"] = {"class_type": "LoadImage", "inputs": {"image": str(source_image)}}
    image_ref: list[Any] = ["6", 0]
    if resize_size and resize_mode != "original":
        width, height = parse_size(resize_size)
        graph["7"] = {"class_type": "ImageScale", "inputs": {
            "image": image_ref, "upscale_method": "lanczos", "width": width, "height": height,
            "crop": "center" if resize_mode == "crop" else "disabled",
        }}
        image_ref = ["7", 0]
    graph["8"] = {"class_type": "VAEEncode", "inputs": {"pixels": image_ref, "vae": vae_ref}}
    graph["9"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": positive, "negative": negative, "latent_image": ["8", 0],
        "seed": _seed(seed), "steps": max(1, min(int(steps), 100)), "cfg": _clip(cfg, 7.0, 0.0, 30.0),
        "sampler_name": str(sampler_name), "scheduler": str(scheduler), "denoise": _clip(denoise, 0.65, 0.0, 1.0),
    }}
    graph.update(_decode_node(["9", 0], vae_ref, tiled_vae=tiled_vae, node_id="10"))
    graph["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": str(filename_prefix)}}
    return graph


def build_checkpoint_inpaint_prompt(
    prompt: str,
    checkpoint_name: str,
    source_image: str,
    mask_image: str,
    *,
    negative_prompt: str = "",
    steps: int = 30,
    cfg: float = 7.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "normal",
    denoise: float = 0.9,
    grow_mask_by: int = 8,
    lora_name: str = "",
    lora_strength: float = 1.0,
    vae_name: str = "",
    tiled_vae: bool = False,
    filename_prefix: str = "DGXCC_Checkpoint_Inpaint",
) -> dict[str, Any]:
    graph, model_ref, clip_ref, vae_ref = _base_checkpoint_graph(checkpoint_name, lora_name=lora_name, lora_strength=lora_strength, vae_name=vae_name)
    positive, negative = _checkpoint_conditioning(graph, clip_ref, prompt, negative_prompt)
    graph["6"] = {"class_type": "LoadImage", "inputs": {"image": str(source_image)}}
    graph["7"] = {"class_type": "LoadImageMask", "inputs": {"image": str(mask_image), "channel": "red"}}
    graph["8"] = {"class_type": "VAEEncodeForInpaint", "inputs": {
        "pixels": ["6", 0], "vae": vae_ref, "mask": ["7", 0], "grow_mask_by": max(0, min(int(grow_mask_by), 64)),
    }}
    graph["9"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": positive, "negative": negative, "latent_image": ["8", 0],
        "seed": _seed(seed), "steps": max(1, min(int(steps), 100)), "cfg": _clip(cfg, 7.0, 0.0, 30.0),
        "sampler_name": str(sampler_name), "scheduler": str(scheduler), "denoise": _clip(denoise, 0.9, 0.0, 1.0),
    }}
    graph.update(_decode_node(["9", 0], vae_ref, tiled_vae=tiled_vae, node_id="10"))
    graph["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": str(filename_prefix)}}
    return graph


def build_checkpoint_outpaint_prompt(
    prompt: str,
    checkpoint_name: str,
    source_image: str,
    *,
    negative_prompt: str = "",
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
    feathering: int = 64,
    steps: int = 30,
    cfg: float = 7.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "normal",
    denoise: float = 0.95,
    lora_name: str = "",
    lora_strength: float = 1.0,
    vae_name: str = "",
    tiled_vae: bool = False,
    filename_prefix: str = "DGXCC_Checkpoint_Outpaint",
) -> dict[str, Any]:
    pads = [max(0, min(int(v), 2048)) for v in (left, top, right, bottom)]
    if not any(pads):
        raise ValueError("At least one outpaint padding value must be greater than zero")
    graph, model_ref, clip_ref, vae_ref = _base_checkpoint_graph(checkpoint_name, lora_name=lora_name, lora_strength=lora_strength, vae_name=vae_name)
    positive, negative = _checkpoint_conditioning(graph, clip_ref, prompt, negative_prompt)
    graph["6"] = {"class_type": "LoadImage", "inputs": {"image": str(source_image)}}
    graph["7"] = {"class_type": "ImagePadForOutpaint", "inputs": {
        "image": ["6", 0], "left": pads[0], "top": pads[1], "right": pads[2], "bottom": pads[3],
        "feathering": max(0, min(int(feathering), 512)),
    }}
    graph["8"] = {"class_type": "VAEEncodeForInpaint", "inputs": {"pixels": ["7", 0], "vae": vae_ref, "mask": ["7", 1], "grow_mask_by": 8}}
    graph["9"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": positive, "negative": negative, "latent_image": ["8", 0],
        "seed": _seed(seed), "steps": max(1, min(int(steps), 100)), "cfg": _clip(cfg, 7.0, 0.0, 30.0),
        "sampler_name": str(sampler_name), "scheduler": str(scheduler), "denoise": _clip(denoise, 0.95, 0.0, 1.0),
    }}
    graph.update(_decode_node(["9", 0], vae_ref, tiled_vae=tiled_vae, node_id="10"))
    graph["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": str(filename_prefix)}}
    return graph


def generate_advanced(
    endpoint: str,
    mode: str,
    prompt: str,
    params: dict[str, Any] | None = None,
    *,
    source: tuple[str, bytes] | None = None,
    references: list[tuple[str, bytes]] | None = None,
    mask: tuple[str, bytes] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[bytes], str]:
    params = dict(params or {})
    image_model = str(params.pop("image_model", "") or "qwen-image-2.1")
    if image_model in {"", "qwen-image-2.1", "qwen21"}:
        return generate_qwen21_advanced(endpoint, mode, prompt, params, source=source, references=references, mask=mask, cancel_check=cancel_check)
    if image_model.startswith("flux2:"):
        if mode not in {"txt2img", "edit"}:
            raise ValueError("FLUX.2 models in Image Studio support text-to-image and reference/instruction editing. Use Extras for standalone upscaling.")
        diffusion_name = image_model.split(":", 1)[1]
        opts = runtime_options(endpoint, timeout=8)
        model_row = next((row for row in opts.get("image_models") or [] if row.get("id") == image_model), None) or {}
        components = model_row.get("components") or {}
        ref_remote: list[str] = []
        if mode == "edit":
            if source:
                ref_remote.append(upload_image(endpoint, source[1], filename=source[0]))
            for item in list(references or [])[:9]:
                ref_remote.append(upload_image(endpoint, item[1], filename=item[0]))
            if not ref_remote:
                raise ValueError("FLUX.2 instruction editing requires at least one source or reference image")
        allowed = {"size", "negative_prompt", "steps", "cfg", "seed", "sampler_name", "batch_size", "flux_guidance", "reference_megapixels", "sharpen", "sharpen_amount", "filename_prefix"}
        graph = build_flux2_prompt(
            prompt,
            diffusion_name,
            text_encoder=str(components.get("text_encoder") or FLUX2_TEXT_ENCODER_DEFAULT),
            vae_name=str(components.get("vae") or FLUX2_VAE_DEFAULT),
            reference_images=ref_remote,
            **{k: v for k, v in params.items() if k in allowed},
        )
        prompt_id = queue_prompt(endpoint, graph)
        images = wait_for_images(endpoint, prompt_id, cancel_check=cancel_check)
        return images, prompt_id
    if not image_model.startswith("checkpoint:"):
        raise ValueError(f"Dashboard rendering profile is not available for image model: {image_model}")
    checkpoint_name = image_model.split(":", 1)[1]
    if mode == "edit":
        raise ValueError("Instruction editing requires Qwen-Image-2.1. Choose Classic img2img for checkpoint models.")
    if mode == "upscale":
        if not source:
            raise ValueError("upscale requires a source image")
        source_remote = upload_image(endpoint, source[1], filename=source[0])
        allowed = {"scale_by", "method", "target_size", "upscale_model", "sharpen", "sharpen_amount", "filename_prefix"}
        graph = build_upscale_prompt(source_remote, **{k: v for k, v in params.items() if k in allowed})
    elif mode == "txt2img":
        low_checkpoint = checkpoint_name.lower()
        is_flux = "flux1" in low_checkpoint or "flux.1" in low_checkpoint
        if is_flux:
            allowed = {"size", "negative_prompt", "steps", "seed", "sampler_name", "scheduler", "batch_size", "lora_name", "lora_strength", "vae_name", "tiled_vae", "flux_guidance", "sharpen", "sharpen_amount", "filename_prefix"}
            flux_params = {k: v for k, v in params.items() if k in allowed}
            flux_params.setdefault("steps", 4 if "schnell" in low_checkpoint else 20)
            flux_params.setdefault("sampler_name", "euler")
            flux_params.setdefault("scheduler", "simple")
            graph = build_flux_checkpoint_prompt(prompt, checkpoint_name, **flux_params)
        else:
            allowed = {"size", "negative_prompt", "steps", "cfg", "seed", "sampler_name", "scheduler", "batch_size", "lora_name", "lora_strength", "vae_name", "tiled_vae", "hires_fix", "hires_scale", "hires_steps", "hires_denoise", "hires_upscaler", "sharpen", "sharpen_amount", "filename_prefix"}
            graph = build_checkpoint_prompt(prompt, checkpoint_name, **{k: v for k, v in params.items() if k in allowed})
    else:
        low_checkpoint = checkpoint_name.lower()
        if "flux1" in low_checkpoint or "flux.1" in low_checkpoint:
            raise ValueError("This FLUX.1 bundle is verified for text-to-image in Image Studio. Use a dedicated FLUX edit/fill model for img2img, inpaint, or outpaint.")
        if not source:
            raise ValueError(f"{mode} requires a source image")
        source_remote = upload_image(endpoint, source[1], filename=source[0])
        common = {"negative_prompt", "steps", "cfg", "seed", "sampler_name", "scheduler", "denoise", "lora_name", "lora_strength", "vae_name", "tiled_vae", "filename_prefix"}
        if mode == "img2img":
            allowed = common | {"resize_size", "resize_mode"}
            graph = build_checkpoint_img2img_prompt(prompt, checkpoint_name, source_remote, **{k: v for k, v in params.items() if k in allowed})
        elif mode == "inpaint":
            if not mask:
                raise ValueError("inpaint requires a mask")
            mask_remote = upload_image(endpoint, mask[1], filename=mask[0])
            allowed = common | {"grow_mask_by"}
            graph = build_checkpoint_inpaint_prompt(prompt, checkpoint_name, source_remote, mask_remote, **{k: v for k, v in params.items() if k in allowed})
        elif mode == "outpaint":
            allowed = common | {"left", "top", "right", "bottom", "feathering"}
            graph = build_checkpoint_outpaint_prompt(prompt, checkpoint_name, source_remote, **{k: v for k, v in params.items() if k in allowed})
        else:
            raise ValueError(f"Unsupported image mode: {mode}")
    prompt_id = queue_prompt(endpoint, graph)
    images = wait_for_images(endpoint, prompt_id, cancel_check=cancel_check)
    return images, prompt_id

def upload_image(endpoint: str, data: bytes, *, filename: str = "input.png", timeout: float = 120.0) -> str:
    root = _root(endpoint)
    name = PathLikeName(filename)
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    response = requests.post(
        root + "/upload/image",
        data={"type": "input", "subfolder": "dgxcc", "overwrite": "true"},
        files={"image": (name, data, mime)},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    uploaded_name = str(payload.get("name") or name)
    subfolder = str(payload.get("subfolder") or "")
    return f"{subfolder}/{uploaded_name}" if subfolder else uploaded_name


def PathLikeName(value: str) -> str:
    # Keep only the final filename component without importing pathlib in a hot path.
    raw = str(value or "input.png").replace("\\", "/").split("/")[-1]
    return raw or "input.png"


def queue_prompt(endpoint: str, graph: dict[str, Any], *, timeout: float = 30.0) -> str:
    root = _root(endpoint)
    response = requests.post(
        root + "/prompt",
        json={"prompt": graph, "client_id": "dgxcc-" + uuid.uuid4().hex},
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    prompt_id = data.get("prompt_id") if isinstance(data, dict) else None
    if not prompt_id:
        error = data.get("error") if isinstance(data, dict) else data
        raise RuntimeError(f"ComfyUI did not return a prompt_id: {error}")
    return str(prompt_id)


def wait_for_images(
    endpoint: str,
    prompt_id: str,
    *,
    timeout_s: float = 7200,
    poll_s: float = 2.0,
    cancel_check: Callable[[], bool] | None = None,
) -> list[bytes]:
    root = _root(endpoint)
    deadline = time.time() + max(10.0, float(timeout_s))
    while time.time() < deadline:
        if cancel_check and cancel_check():
            try:
                requests.post(root + "/interrupt", timeout=5)
            except Exception:
                pass
            raise RuntimeError("Image job was cancelled")
        response = requests.get(root + f"/history/{prompt_id}", timeout=20)
        if response.status_code == 404:
            time.sleep(poll_s)
            continue
        response.raise_for_status()
        history = response.json()
        item = history.get(prompt_id) if isinstance(history, dict) else None
        if not item:
            time.sleep(poll_s)
            continue
        status = item.get("status") or {}
        if status.get("status_str") == "error":
            messages = status.get("messages") or []
            raise RuntimeError("ComfyUI generation failed: " + str(messages)[-5000:])
        outputs = item.get("outputs") or {}
        image_refs: list[dict[str, Any]] = []
        for output in outputs.values():
            if isinstance(output, dict):
                image_refs.extend(x for x in (output.get("images") or []) if isinstance(x, dict))
        if image_refs:
            images = []
            for ref in image_refs:
                query = urlencode({
                    "filename": ref.get("filename", ""),
                    "subfolder": ref.get("subfolder", ""),
                    "type": ref.get("type", "output"),
                })
                view = requests.get(root + "/view?" + query, timeout=600)
                view.raise_for_status()
                images.append(view.content)
            return images
        time.sleep(poll_s)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out")


def generate_qwen21(
    endpoint: str,
    prompt: str,
    params: dict[str, Any] | None = None,
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[bytes], str]:
    params = dict(params or {})
    size = params.pop("size", "1024x1024")
    n = max(1, min(int(params.pop("n", 1)), 4))
    params.setdefault("batch_size", n)
    allowed = {
        "negative_prompt", "steps", "cfg", "seed", "sampler_name", "scheduler",
        "batch_size", "filename_prefix", "lora_name", "lora_strength", "hires_fix",
        "hires_scale", "hires_steps", "hires_denoise", "hires_upscaler", "tiled_vae",
        "sharpen", "sharpen_amount",
    }
    unknown = sorted(set(params).difference(allowed))
    if unknown:
        raise ValueError("Unsupported ComfyUI image parameters: " + ", ".join(unknown))
    graph = build_qwen21_prompt(prompt, size=size, **params)
    prompt_id = queue_prompt(endpoint, graph)
    images = wait_for_images(endpoint, prompt_id, cancel_check=cancel_check)
    return images, prompt_id


def generate_qwen21_advanced(
    endpoint: str,
    mode: str,
    prompt: str,
    params: dict[str, Any] | None = None,
    *,
    source: tuple[str, bytes] | None = None,
    references: list[tuple[str, bytes]] | None = None,
    mask: tuple[str, bytes] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[bytes], str]:
    params = dict(params or {})
    mode = str(mode or "txt2img")
    if mode == "txt2img":
        return generate_qwen21(endpoint, prompt, params, cancel_check=cancel_check)

    if not source:
        raise ValueError(f"{mode} requires a source image")
    source_remote = upload_image(endpoint, source[1], filename=source[0])
    ref_remote = [upload_image(endpoint, data, filename=name) for name, data in (references or [])]

    if mode in {"edit", "img2img"}:
        allowed = {
            "negative_prompt", "resolution", "steps", "cfg", "seed", "sampler_name", "scheduler",
            "batch_size", "edit_mode", "denoise", "resize_size", "resize_mode", "filename_prefix",
            "lora_name", "lora_strength", "tiled_vae",
        }
        clean = {k: v for k, v in params.items() if k in allowed}
        if mode == "img2img":
            clean["edit_mode"] = "classic"
        graph = build_qwen21_edit_prompt(prompt, source_remote, reference_images=ref_remote, **clean)
    elif mode == "inpaint":
        if not mask:
            raise ValueError("inpaint requires a mask")
        mask_remote = upload_image(endpoint, mask[1], filename=mask[0])
        allowed = {"negative_prompt", "steps", "cfg", "seed", "sampler_name", "scheduler", "denoise", "grow_mask_by", "resolution", "filename_prefix", "tiled_vae"}
        clean = {k: v for k, v in params.items() if k in allowed}
        graph = build_qwen21_inpaint_prompt(prompt, source_remote, mask_remote, **clean)
    elif mode == "outpaint":
        allowed = {"negative_prompt", "left", "top", "right", "bottom", "feathering", "steps", "cfg", "seed", "sampler_name", "scheduler", "denoise", "resolution", "filename_prefix", "tiled_vae"}
        clean = {k: v for k, v in params.items() if k in allowed}
        graph = build_qwen21_outpaint_prompt(prompt, source_remote, **clean)
    elif mode == "upscale":
        allowed = {"scale_by", "method", "target_size", "upscale_model", "sharpen", "sharpen_amount", "filename_prefix"}
        clean = {k: v for k, v in params.items() if k in allowed}
        graph = build_upscale_prompt(source_remote, **clean)
    else:
        raise ValueError(f"Unsupported image mode: {mode}")

    prompt_id = queue_prompt(endpoint, graph)
    images = wait_for_images(endpoint, prompt_id, cancel_check=cancel_check)
    return images, prompt_id


def openai_image_response(images: list[bytes], *, instance: str = "", node: str = "") -> dict[str, Any]:
    return {
        "created": int(time.time()),
        "data": [{"b64_json": base64.b64encode(image).decode("ascii")} for image in images],
        "dgxcc": {"instance": instance, "node": node, "backend": "comfyui"},
    }
