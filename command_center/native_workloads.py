from __future__ import annotations

import shlex
import time
import re
from dataclasses import dataclass

from .config import load_secrets, save_secrets
from .backend_versions import image, capture_digest
from .executor import Node, Executor
from .util import secret_token

VLLM_IMAGE = image("vllm_image")
OMNI_IMAGE = image("vllm_omni_image")
QWEN_MODEL = "Qwen/Qwen3.8-27B"
QWEN_IMAGE = "Qwen/Qwen-Image-2.1"
WAN_T2V = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
WAN_I2V = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
COMFYUI_UPSTREAM = "https://github.com/Comfy-Org/ComfyUI.git"
COMFY_QWEN21_IMAGE_PREFIX = "comfyui-qwen21"

KNOWN_CONTAINERS = [
    "dgx-vllm-single",
    "dgx-omni",
    "comfyui",
    "trtllm-multinode",
    "qwen38-flash-next",
    "muse-glimmer-1.5-tf",
    "glm53-spark",
    "dsv41-1017-exl3-tf",
    "dsv41-vision",
]
# Model servers that run as user services instead of containers.
KNOWN_UNITS = ["flare-pair.service"]
PAIR_WORKLOADS = {"qwen38-flash-next", "glm53-spark", "dsv41-1017-exl3-tf", *KNOWN_UNITS}
KNOWN_TMUX = [
    "dgx-ray-head",
    "dgx-ray-worker",
    "dgx-vllm-api",
    "dgx-trtllm-api",
    "dgxcc-ray-head",
    "dgxcc-ray-worker",
    "dgxcc-vllm-api",
    "dgxcc-trtllm-api",
]


@dataclass
class NativeResult:
    node: str
    workload: str
    containers: list[dict]
    models: list[str]
    endpoint: str = ""
    notes: list[str] | None = None

    def registry_record(self):
        return {
            "type": "native-v4",
            "node": self.node,
            "containers": self.containers,
            "models": self.models,
            "endpoint": self.endpoint,
            "notes": self.notes or [],
        }


def ensure_docker(node: Node):
    ex = Executor(node)
    p = ex.command("docker info >/dev/null 2>&1", timeout=20)
    if p.returncode != 0:
        raise RuntimeError(
            f"{node.name}: Docker is not usable by {node.ssh_user or 'the current user'}. "
            "Add the user to the docker group and reconnect."
        )
    p = ex.command("nvidia-smi -L >/dev/null 2>&1", timeout=20)
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: NVIDIA GPU/driver is not available")


def known_gpu_workloads(node: Node):
    ex = Executor(node)
    p = ex.command("docker ps --format '{{.Names}}' 2>/dev/null || true", timeout=15)
    names = [x.strip() for x in p.stdout.splitlines() if x.strip()]
    found = [n for n in names if n in KNOWN_CONTAINERS or n.startswith("node-")]
    for unit in KNOWN_UNITS:
        if ex.command(f"systemctl --user is-active {shlex.quote(unit)} 2>/dev/null || true", timeout=15).stdout.strip() == "active":
            found.append(unit)
    return found


def stop_known_gpu_workloads(node: Node, preserve: set[str] | None = None):
    preserve = preserve or set()
    ex = Executor(node)
    for session in KNOWN_TMUX:
        if session not in preserve:
            ex.command(f"tmux kill-session -t {shlex.quote(session)} 2>/dev/null || true", timeout=20)
    for unit in KNOWN_UNITS:
        if unit not in preserve:
            ex.command(f"systemctl --user disable --now {shlex.quote(unit)} 2>/dev/null || true", timeout=90)
    p = ex.command("docker ps -a --format '{{.Names}}' 2>/dev/null || true", timeout=15)
    names = [x.strip() for x in p.stdout.splitlines() if x.strip()]
    targets = [
        n for n in names
        if (n in KNOWN_CONTAINERS or n.startswith("node-")) and n not in preserve
    ]
    if targets:
        quoted = " ".join(shlex.quote(n) for n in targets)
        ex.command(f"docker rm -f {quoted} >/dev/null 2>&1 || true", timeout=120)


def _api_key():
    sec = load_secrets()
    key = sec.get("vllm_api_key")
    if not key:
        key = secret_token(24)
    if sec.get("vllm_api_key") != key:
        sec["vllm_api_key"] = key
        save_secrets(sec)
    return key


def _hf_env():
    sec = load_secrets()
    token = sec.get("hf_token", "")
    if token and sec.get("hf_token") != token:
        sec["hf_token"] = token
        save_secrets(sec)
    return token


def _model_cache_path(model: str | None):
    if not model:
        return ""
    return "$HOME/.cache/huggingface/hub/models--" + model.replace("/", "--")


def _startup_snapshot(node: Node, container: str, model: str | None = None):
    """Return a concise, non-secret startup snapshot for progress reporting."""
    ex = Executor(node)
    details = []
    cache_path = _model_cache_path(model)
    if cache_path:
        p = ex.command(
            f'if [ -d "{cache_path}" ]; then du -sh "{cache_path}" 2>/dev/null | awk \'{{print $1}}\'; fi',
            timeout=15,
        )
        if p.stdout.strip():
            details.append(f"cache={p.stdout.strip()}")

    p = ex.command(
        f"docker logs --tail 80 {shlex.quote(container)} 2>&1 || true",
        timeout=20,
    )
    lines = [x.strip() for x in p.stdout.splitlines() if x.strip()]
    useful = []
    keywords = (
        "download", "fetch", "xet", "loading", "load model", "checkpoint",
        "initializ", "compile", "cuda graph", "warm", "ready", "startup",
        "error", "exception", "traceback", "%|", "safetensor",
    )
    for line in lines:
        low = line.lower()
        if any(k in low for k in keywords):
            useful.append(line)
    last = useful[-1] if useful else (lines[-1] if lines else "")
    if last:
        # Avoid flooding the terminal with extremely long structured log lines.
        last = re.sub(r"\x1b\[[0-9;]*m", "", last)
        if len(last) > 220:
            last = last[-220:]
        details.append(last)

    p = ex.command(
        f"docker stats --no-stream --format '{{{{.CPUPerc}}}} {{{{.MemUsage}}}}' {shlex.quote(container)} 2>/dev/null || true",
        timeout=15,
    )
    if p.stdout.strip():
        details.append(f"container={p.stdout.strip()}")
    return " | ".join(details)


def _wait_http(node: Node, url: str, timeout: int, container: str, model: str | None = None):
    ex = Executor(node)
    elapsed = 0
    while elapsed < timeout:
        p = ex.command(f"curl -fsS --max-time 3 {shlex.quote(url)} >/dev/null 2>&1", timeout=8)
        if p.returncode == 0:
            print(f"  {node.name}: READY after {elapsed // 60}m {elapsed % 60:02d}s")
            return True
        running = ex.command(
            f"docker ps --format '{{{{.Names}}}}' | grep -qx {shlex.quote(container)}",
            timeout=10,
        )
        if running.returncode != 0:
            logs = ex.command(f"docker logs --tail 120 {shlex.quote(container)} 2>&1 || true", timeout=20)
            raise RuntimeError(
                f"{node.name}: {container} exited during startup.\n{logs.stdout[-7000:]}"
            )
        time.sleep(10)
        elapsed += 10
        if elapsed % 30 == 0:
            snapshot = _startup_snapshot(node, container, model)
            base = f"  {node.name}: starting ({elapsed // 60}m {elapsed % 60:02d}s)"
            print(base + (f" | {snapshot}" if snapshot else ""), flush=True)
    logs = ex.command(f"docker logs --tail 120 {shlex.quote(container)} 2>&1 || true", timeout=20)
    tail = logs.stdout[-7000:].strip()
    if tail:
        print(f"\n{node.name}: final startup log excerpt:\n{tail}")
    return False


def install_vllm(
    node: Node,
    model: str,
    *,
    workload_id: str,
    runtime: dict | None = None,
    stop_conflicts: bool = False,
):
    runtime = runtime or {}
    container = str(runtime.get("container") or "dgx-vllm-single")
    port = int(runtime.get("port") or 8000)
    max_model_len = runtime.get("max_model_len") or 65536
    if max_model_len != "auto":
        max_model_len = int(max_model_len)
    # Upstream vllm/vllm-openai images already have an entrypoint; naming it
    # keeps "vllm serve" from being passed to it twice.
    entrypoint = str(runtime.get("entrypoint") or "")
    gpu_memory = float(runtime.get("gpu_memory_utilization") or 0.70)
    max_num_seqs = int(runtime.get("max_num_seqs") or 4)
    configured_image = image(str(runtime.get("image_key") or "vllm_image"))
    extra_args = [str(value) for value in (runtime.get("args") or [])]
    reasoning_parser = runtime.get("reasoning_parser")
    tool_parser = runtime.get("tool_call_parser")

    ensure_docker(node)
    if stop_conflicts:
        stop_known_gpu_workloads(node)
    else:
        conflicts = [x for x in known_gpu_workloads(node) if x != container]
        if conflicts:
            raise RuntimeError(f"{node.name}: GPU workload(s) already running: {', '.join(conflicts)}")

    ex = Executor(node)
    key = _api_key()
    hf = _hf_env()
    ex.command(
        'mkdir -p "$HOME/.cache/huggingface" "$HOME/.cache/vllm" "$HOME/.triton"',
        timeout=20,
    )
    ex.command(f"docker rm -f {shlex.quote(container)} >/dev/null 2>&1 || true", timeout=60)
    env = f"-e HF_TOKEN={shlex.quote(hf)} " if hf else ""
    parser_flags = []
    if reasoning_parser:
        parser_flags += ["--reasoning-parser", str(reasoning_parser)]
    if tool_parser:
        parser_flags += ["--enable-auto-tool-choice", "--tool-call-parser", str(tool_parser)]
    all_extra = " ".join(shlex.quote(value) for value in parser_flags + extra_args)
    cmd = (
        f"docker pull {shlex.quote(configured_image)} && "
        f"docker run -d --name {shlex.quote(container)} --restart unless-stopped "
        "--gpus all --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 "
        f"{env}"
        '-v "$HOME/.cache/huggingface:/root/.cache/huggingface" '
        '-v "$HOME/.cache/vllm:/root/.cache/vllm" '
        '-v "$HOME/.triton:/root/.triton" '
        + (f"--entrypoint {shlex.quote(entrypoint)} {shlex.quote(configured_image)} serve " if entrypoint
           else f"{shlex.quote(configured_image)} vllm serve ")
        + f"{shlex.quote(model)} "
        f"--tensor-parallel-size 1 --max-model-len {max_model_len} "
        f"--gpu-memory-utilization {gpu_memory} --max-num-seqs {max_num_seqs} "
        f"--host 0.0.0.0 --port {port} {all_extra} "
        f"--api-key {shlex.quote(key)}"
    )
    p = ex.command(cmd, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())
    capture_digest(node, runtime.get("image_key", "vllm_image"), configured_image)
    if not _wait_http(node, f"http://127.0.0.1:{port}/health", 2700, container, model):
        raise RuntimeError(f"{node.name}: vLLM did not become healthy within 45 minutes")
    endpoint = f"http://{node.management_ip or '127.0.0.1'}:{port}/v1"
    return NativeResult(
        node=node.name,
        workload=workload_id,
        containers=[{"node": node.name, "name": container, "image": configured_image}],
        models=[model],
        endpoint=endpoint,
        notes=["API key is stored in Command Center secrets on the controller."],
    )


def install_script_recipe(node: Node, manifest: dict, *, stop_conflicts: bool = False):
    """Run a third-party one-Spark recipe, pinned to a commit, through its own start script."""
    recipe = manifest["recipe"]
    container = recipe["container"]
    ensure_docker(node)
    if stop_conflicts:
        stop_known_gpu_workloads(node, preserve={container})
    else:
        conflicts = [x for x in known_gpu_workloads(node) if x != container]
        if conflicts:
            raise RuntimeError(f"{node.name}: GPU workload(s) already running: {', '.join(conflicts)}")
    name = recipe["repo"].rsplit("/", 1)[-1].removesuffix(".git")
    env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in (recipe.get("env") or {}).items())
    start = " ".join(shlex.quote(x) for x in recipe["start"])
    # The key and token arrive on stdin, so neither shows in a process list.
    script = f'''set -e
IFS= read -r KEY; IFS= read -r HF_TOKEN || true
[ -z "$HF_TOKEN" ] || export HF_TOKEN
exec </dev/null
KEYFILE="$HOME/"{shlex.quote(recipe["api_key_file"])}
mkdir -p "$(dirname "$KEYFILE")"; (umask 077; printf '%s\\n' "$KEY" >"$KEYFILE"); chmod 600 "$KEYFILE"
D="$HOME/.local/share/dgx-spark-command-center/recipes/"{shlex.quote(name)}
[ -d "$D/.git" ] || git clone -q {shlex.quote(recipe["repo"])} "$D"
cd "$D"
git cat-file -e {recipe["commit"]} 2>/dev/null || git fetch -q origin
git -c advice.detachedHead=false checkout -q {recipe["commit"]}
env {env} {start} 2>&1
docker update --restart unless-stopped {shlex.quote(container)} >/dev/null'''
    p = Executor(node).command(script, timeout=3 * 3600, input_text=f"{_api_key()}\n{_hf_env()}\n")
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: {manifest['name']} did not start:\n{((p.stdout or '') + (p.stderr or ''))[-3000:]}")
    return NativeResult(
        node=node.name,
        workload=manifest["id"],
        containers=[{"node": node.name, "name": container}],
        models=[recipe["served_model"]],
        endpoint=f"http://{node.management_ip or '127.0.0.1'}:{int(recipe['port'])}/v1",
        notes=["API key is stored in Command Center secrets on the controller."],
    )


def install_qwen_single(node: Node, *, stop_conflicts: bool = False):
    return install_vllm(
        node,
        QWEN_MODEL,
        workload_id="qwen38-vllm-single",
        runtime={
            "reasoning_parser": "qwen3",
            "tool_call_parser": "qwen3_coder",
        },
        stop_conflicts=stop_conflicts,
    )


def install_omni(node: Node, model: str, kind: str, *, stop_conflicts: bool = False):
    ensure_docker(node)
    if stop_conflicts:
        stop_known_gpu_workloads(node)
    else:
        conflicts = [x for x in known_gpu_workloads(node) if x != "dgx-omni"]
        if conflicts:
            raise RuntimeError(f"{node.name}: GPU workload(s) already running: {', '.join(conflicts)}")

    ex = Executor(node)
    key = _api_key()
    hf = _hf_env()
    ex.command(
        'mkdir -p "$HOME/.cache/huggingface" "$HOME/.cache/vllm" "$HOME/.triton" "$HOME/dgx-omni-output"',
        timeout=20,
    )
    ex.command("docker rm -f dgx-omni >/dev/null 2>&1 || true", timeout=60)
    env = f"-e HF_TOKEN={shlex.quote(hf)} " if hf else ""
    flags = "--max-num-seqs 1"
    if kind == "qwen-image":
        flags = "--step-execution --max-num-seqs 2 --vae-use-slicing --vae-use-tiling"
    cache_path = _model_cache_path(model)
    cached = ex.command(f'if [ -d "{cache_path}" ]; then du -sh "{cache_path}" 2>/dev/null | cut -f1; fi', timeout=15)
    if cached.stdout.strip():
        print(f"  {node.name}: existing model cache detected ({cached.stdout.strip()}); starting {model}...")
    else:
        print(f"  {node.name}: first launch will download {model}; live cache/log progress will appear below.")
    print(f"  {node.name}: checking/pulling runtime image {OMNI_IMAGE}...")
    pull = ex.command(f"docker pull {shlex.quote(OMNI_IMAGE)}", timeout=1800)
    if pull.returncode != 0:
        raise RuntimeError(f"{node.name}: failed to pull {OMNI_IMAGE}: {(pull.stderr or pull.stdout).strip()}")
    capture_digest(node, "vllm_omni_image", OMNI_IMAGE)
    if kind == "qwen-image":
        # Qwen-Image-2.1 model metadata declares QwenImage21Pipeline. Some
        # vLLM-Omni nightly images lag the model release and do not yet
        # register that class. Detect this immediately instead of waiting
        # for a doomed 45-minute health timeout.
        capability_cmd = (
            f"docker run --rm --entrypoint python {shlex.quote(OMNI_IMAGE)} "
            "-c \"from vllm_omni.diffusion.registry import _DIFFUSION_MODELS; "
            "import sys; sys.exit(0 if 'QwenImage21Pipeline' in _DIFFUSION_MODELS else 42)\""
        )
        capability = ex.command(capability_cmd, timeout=180)
        if capability.returncode != 0:
            raise RuntimeError(
                f"{node.name}: installed vLLM-Omni runtime does not register "
                "QwenImage21Pipeline, so Qwen-Image-2.1 cannot start with this "
                "runtime. Use the qwen-image21-comfyui workload/image-farm "
                "profile instead, or retry the API workload after a newer "
                "vLLM-Omni image is available."
            )
    print(f"  {node.name}: runtime image ready; launching {model}...")
    cmd = (
        "docker run -d --name dgx-omni --restart unless-stopped "
        "--gpus all --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 "
        f"{env}"
        '-v "$HOME/.cache/huggingface:/root/.cache/huggingface" '
        '-v "$HOME/.cache/vllm:/root/.cache/vllm" '
        '-v "$HOME/.triton:/root/.triton" '
        '-v "$HOME/dgx-omni-output:/output" '
        f"{shlex.quote(OMNI_IMAGE)} vllm serve {shlex.quote(model)} --omni "
        f"--host 0.0.0.0 --port 8091 {flags} --api-key {shlex.quote(key)}"
    )
    p = ex.command(cmd, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())
    # Some multimodal startup paths expose health after substantial model init.
    if not _wait_http(node, "http://127.0.0.1:8091/health", 2700, "dgx-omni", model):
        raise RuntimeError(f"{node.name}: vLLM-Omni did not become healthy within 45 minutes")
    endpoint = f"http://{node.management_ip}:8091"
    wid = {
        "qwen-image": "qwen-image21-omni",
        "wan-t2v": "wan22-t2v-omni",
        "wan-i2v": "wan22-i2v-omni",
    }[kind]
    return NativeResult(
        node=node.name,
        workload=wid,
        containers=[{"node": node.name, "name": "dgx-omni", "image": OMNI_IMAGE}],
        models=[model],
        endpoint=endpoint,
    )


def install_comfyui(node: Node, *, stop_conflicts: bool = False):
    ensure_docker(node)
    if stop_conflicts:
        stop_known_gpu_workloads(node)
    else:
        conflicts = [x for x in known_gpu_workloads(node) if x != "comfyui"]
        if conflicts:
            raise RuntimeError(f"{node.name}: GPU workload(s) already running: {', '.join(conflicts)}")

    ex = Executor(node)
    base = "$HOME/dgx-spark-playbooks"
    prep = f'''set -e
if [ -d {base}/.git ]; then
  git -C {base} pull --ff-only
else
  git clone https://github.com/NVIDIA/dgx-spark-playbooks.git {base}
fi
if [ -d {base}/nvidia/playbook-comfyui ]; then
  work={base}/nvidia/playbook-comfyui
elif [ -d {base}/nvidia/station-comfyui ]; then
  work={base}/nvidia/station-comfyui
else
  echo "No NVIDIA ComfyUI playbook directory found" >&2
  exit 2
fi
cd "$work"
if ! docker image inspect comfyui >/dev/null 2>&1; then
  docker build -t comfyui -f assets/Dockerfile .
fi
mkdir -p models output input
'''
    p = ex.command(prep, timeout=2400)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())

    work = _comfyui_workdir(ex)
    ex.command("docker rm -f comfyui >/dev/null 2>&1 || true", timeout=60)
    bind = node.management_ip or "0.0.0.0"
    launch = f'''cd {shlex.quote(work)} && docker run -d --name comfyui --restart unless-stopped \
 --gpus all --ipc host --ulimit memlock=-1 \
 -p {shlex.quote(bind)}:8188:8188 \
 -v "$(pwd)/models:/opt/ComfyUI/models" \
 -v "$(pwd)/output:/opt/ComfyUI/output" \
 -v "$(pwd)/input:/opt/ComfyUI/input" \
 -v "$(pwd)/assets/workflows:/opt/ComfyUI/user/default/workflows" \
 -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
 comfyui'''
    p = ex.command(launch, timeout=120)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())
    health_host = node.management_ip or "127.0.0.1"
    if not _wait_http(node, f"http://{health_host}:8188", 600, "comfyui"):
        raise RuntimeError(f"{node.name}: ComfyUI did not become healthy within 10 minutes")
    return NativeResult(
        node=node.name,
        workload="nvidia-comfyui",
        containers=[{"node": node.name, "name": "comfyui", "image": "comfyui"}],
        models=[],
        endpoint=f"http://{node.management_ip}:8188",
        notes=["ComfyUI base installed. Add model tiers or Qwen/Wan workflows from Guided Workflow."],
    )


def _comfyui_workdir(ex: Executor) -> str:
    """Return the active NVIDIA ComfyUI playbook directory on the node."""
    cmd = r'''
if [ -d "$HOME/dgx-spark-playbooks/nvidia/playbook-comfyui" ]; then
  printf '%s' "$HOME/dgx-spark-playbooks/nvidia/playbook-comfyui"
elif [ -d "$HOME/dgx-spark-playbooks/nvidia/station-comfyui" ]; then
  printf '%s' "$HOME/dgx-spark-playbooks/nvidia/station-comfyui"
else
  exit 1
fi
'''
    p = ex.command(cmd, timeout=20)
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError("NVIDIA ComfyUI playbook directory was not found after repository update")
    return p.stdout.strip()


def _comfy_has_node(node: Node, node_type: str) -> bool:
    ex = Executor(node)
    host = node.management_ip or "127.0.0.1"
    needle = f'"{node_type}"'
    p = ex.command(
        f"curl -fsS --max-time 10 http://{shlex.quote(host)}:8188/object_info 2>/dev/null | grep -Fq {shlex.quote(needle)}",
        timeout=20,
    )
    return p.returncode == 0


def _resolve_qwen21_comfy_ref(node: Node) -> str:
    """Resolve an exact upstream ComfyUI master SHA and verify Qwen-Image-2.1 support."""
    ex = Executor(node)
    p = ex.command(
        f"git ls-remote {shlex.quote(COMFYUI_UPSTREAM)} refs/heads/master | awk '{{print $1}}'",
        timeout=60,
    )
    ref = p.stdout.strip()
    if p.returncode != 0 or not re.fullmatch(r"[0-9a-fA-F]{40}", ref):
        raise RuntimeError(
            f"{node.name}: could not resolve current upstream ComfyUI revision: "
            f"{(p.stderr or p.stdout).strip()[-1000:]}"
        )
    raw = (
        "https://raw.githubusercontent.com/Comfy-Org/ComfyUI/"
        + ref
        + "/comfy_extras/nodes_qwen.py"
    )
    verify = ex.command(
        f"curl -fsSL --retry 3 --max-time 30 {shlex.quote(raw)} "
        "| grep -Fq 'class TextEncodeQwenImage21'",
        timeout=60,
    )
    if verify.returncode != 0:
        raise RuntimeError(
            f"{node.name}: upstream ComfyUI {ref[:12]} does not contain "
            "TextEncodeQwenImage21; refusing to build an unverified image."
        )
    return ref


def _qwen21_overlay_dockerfile(ref: str) -> str:
    """Overlay current ComfyUI core on NVIDIA's DGX Spark-optimized base image."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", ref):
        raise ValueError("ComfyUI ref must be a full 40-character Git SHA")
    return f"""FROM comfyui
WORKDIR /opt/ComfyUI
RUN git remote set-url origin {COMFYUI_UPSTREAM} && \
    git fetch --depth 1 origin {ref} && \
    git reset --hard {ref} && \
    grep -Fq 'class TextEncodeQwenImage21' comfy_extras/nodes_qwen.py
RUN sed -i '/^torch\\b/d; /^torchvision\\b/d; /^torchaudio\\b/d; /^nvidia/d' requirements.txt && \
    pip install --no-cache-dir -r requirements.txt
LABEL org.dgxcc.comfyui.qwen21.ref="{ref}"
EXPOSE 8188
CMD ["python", "main.py", "--listen", "0.0.0.0", "--port", "8188"]
"""


def _launch_comfyui_image(node: Node, work: str, image: str):
    ex = Executor(node)
    ex.command("docker rm -f comfyui >/dev/null 2>&1 || true", timeout=60)
    bind = node.management_ip or "0.0.0.0"
    launch = f'''cd {shlex.quote(work)} && docker run -d --name comfyui --restart unless-stopped \
 --gpus all --ipc host --ulimit memlock=-1 \
 -p {shlex.quote(bind)}:8188:8188 \
 -v "$(pwd)/models:/opt/ComfyUI/models" \
 -v "$(pwd)/output:/opt/ComfyUI/output" \
 -v "$(pwd)/input:/opt/ComfyUI/input" \
 -v "$(pwd)/assets/workflows:/opt/ComfyUI/user/default/workflows" \
 -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
 {shlex.quote(image)}'''
    p = ex.command(launch, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(
            f"{node.name}: ComfyUI container failed to start: "
            f"{(p.stderr or p.stdout)[-3000:]}"
        )
    host = node.management_ip or "127.0.0.1"
    if not _wait_http(node, f"http://{host}:8188", 900, "comfyui"):
        raise RuntimeError(f"{node.name}: ComfyUI did not become healthy")


def _rebuild_comfyui_for_qwen21(node: Node):
    """Build a Qwen-2.1-capable overlay on NVIDIA's DGX Spark ComfyUI base."""
    ex = Executor(node)
    print(
        f"  {node.name}: NVIDIA's DGX Spark ComfyUI base is older than "
        "Qwen-Image-2.1; building a verified current-core overlay...",
        flush=True,
    )
    repo = "$HOME/dgx-spark-playbooks"
    refresh = f'''set -e
if [ -d "{repo}/.git" ]; then
  git -C "{repo}" fetch --all --prune
  git -C "{repo}" pull --ff-only
else
  git clone https://github.com/NVIDIA/dgx-spark-playbooks.git "{repo}"
fi
'''
    p = ex.command(refresh, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(
            f"{node.name}: could not update NVIDIA DGX Spark playbook: "
            f"{(p.stderr or p.stdout)[-3000:]}"
        )
    work = _comfyui_workdir(ex)
    if ex.command("docker image inspect comfyui >/dev/null 2>&1", timeout=30).returncode != 0:
        print(f"  {node.name}: building NVIDIA DGX Spark ComfyUI base image...", flush=True)
        b = ex.command(
            f"cd {shlex.quote(work)} && docker build -t comfyui -f assets/Dockerfile .",
            timeout=3600,
        )
        if b.returncode != 0:
            raise RuntimeError(
                f"{node.name}: NVIDIA Spark ComfyUI base build failed: "
                f"{(b.stderr or b.stdout)[-5000:]}"
            )
    ref = _resolve_qwen21_comfy_ref(node)
    image = f"{COMFY_QWEN21_IMAGE_PREFIX}:{ref[:12]}"
    print(
        f"  {node.name}: verified upstream ComfyUI {ref[:12]} contains "
        "TextEncodeQwenImage21.",
        flush=True,
    )
    if ex.command(
        f"docker image inspect {shlex.quote(image)} >/dev/null 2>&1",
        timeout=30,
    ).returncode != 0:
        dockerfile = _qwen21_overlay_dockerfile(ref)
        build_cmd = (
            "cat > /tmp/Dockerfile.dgx-qwen21 <<'DGXCC_DOCKERFILE'\n"
            + dockerfile
            + "\nDGXCC_DOCKERFILE\n"
            + f"docker build -t {shlex.quote(image)} -f /tmp/Dockerfile.dgx-qwen21 /tmp"
        )
        print(f"  {node.name}: building {image}...", flush=True)
        b = ex.command(build_cmd, timeout=3600)
        if b.returncode != 0:
            raise RuntimeError(
                f"{node.name}: Qwen-capable ComfyUI overlay build failed: "
                f"{(b.stderr or b.stdout)[-7000:]}"
            )
    else:
        print(f"  {node.name}: reusing verified overlay image {image}.", flush=True)

    source_check = ex.command(
        f"docker run --rm --entrypoint /bin/bash {shlex.quote(image)} "
        "-lc \"git rev-parse HEAD && grep -Fq 'class TextEncodeQwenImage21' "
        "comfy_extras/nodes_qwen.py\"",
        timeout=120,
    )
    if source_check.returncode != 0:
        raise RuntimeError(
            f"{node.name}: built overlay image does not contain required Qwen source: "
            f"{(source_check.stderr or source_check.stdout)[-3000:]}"
        )

    _launch_comfyui_image(node, work, image)
    if not _comfy_has_node(node, "TextEncodeQwenImage21"):
        logs = ex.command("docker logs --tail 250 comfyui 2>&1 || true", timeout=30)
        revision = ex.command(
            "docker exec comfyui git -C /opt/ComfyUI rev-parse HEAD 2>/dev/null || true",
            timeout=20,
        ).stdout.strip()
        raise RuntimeError(
            f"{node.name}: ComfyUI source {revision or ref[:12]} contains "
            "TextEncodeQwenImage21 but the running server did not register it. "
            "This indicates a startup/import failure.\n"
            f"Recent ComfyUI logs:\n{logs.stdout[-9000:]}"
        )
    print(
        f"  {node.name}: TextEncodeQwenImage21 verified in running ComfyUI "
        f"({ref[:12]}).",
        flush=True,
    )
    return image, ref


def install_qwen_image_comfyui(node: Node, *, stop_conflicts: bool = False):
    """Install a verified Qwen-Image-2.1 ComfyUI runtime and matching official workflow assets."""
    result = install_comfyui(node, stop_conflicts=stop_conflicts)
    ex = Executor(node)

    # TextEncodeQwenImage21 is a native ComfyUI node used by the official
    # Qwen-Image-2.1 workflow. A cached older ComfyUI image can look healthy
    # while being too old to provide this node.
    qwen_image_runtime = ""
    qwen_comfy_ref = ""
    if not _comfy_has_node(node, "TextEncodeQwenImage21"):
        qwen_image_runtime, qwen_comfy_ref = _rebuild_comfyui_for_qwen21(node)
    else:
        qwen_image_runtime = ex.command(
            "docker inspect comfyui --format '{{.Config.Image}}' 2>/dev/null || true",
            timeout=20,
        ).stdout.strip() or "comfyui"

    token = _hf_env()
    work = _comfyui_workdir(ex)
    env = f"-e HF_TOKEN={shlex.quote(token)} " if token else ""

    # Match the exact default files referenced by Comfy-Org's current official
    # Qwen-Image-2.1 T2I/edit workflows: INT8 ConvRot diffusion + text encoder,
    # and BF16 VAE. Existing BF16 model files remain available as alternatives.
    assets = [
        ("diffusion model", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors"),
        ("text encoder", "text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
        ("VAE", "vae/qwen_image_2.1_vae_bf16.safetensors"),
    ]
    ex.command(
        f"cd {shlex.quote(work)} && mkdir -p models/diffusion_models models/text_encoders models/vae assets/workflows",
        timeout=30,
    )
    for label, spec in assets:
        present = ex.command(
            f"cd {shlex.quote(work)} && test -s {shlex.quote('models/' + spec)}",
            timeout=15,
        ).returncode == 0
        if present:
            size = ex.command(
                f"cd {shlex.quote(work)} && du -sh {shlex.quote('models/' + spec)} 2>/dev/null | cut -f1",
                timeout=15,
            ).stdout.strip()
            suffix = f" ({size})" if size else ""
            print(f"  {node.name}: Qwen-Image {label} already present{suffix}.", flush=True)
            continue
        print(f"  {node.name}: downloading Qwen-Image {label}: {spec}", flush=True)
        download = (
            f"cd {shlex.quote(work)} && "
            f"docker run --rm {env}-e SPEC={shlex.quote(spec)} "
            f"-v \"$(pwd)/models:/models\" --entrypoint /bin/bash {shlex.quote(VLLM_IMAGE)} "
            "-lc 'hf download Comfy-Org/Qwen-Image-2.1 \"$SPEC\" --local-dir /models'"
        )
        p = ex.command(download, timeout=10800)
        if p.returncode != 0:
            raise RuntimeError(
                f"{node.name}: failed downloading Qwen-Image {label} ({spec}): {(p.stderr or p.stdout)[-5000:]}"
            )
        verify = ex.command(
            f"cd {shlex.quote(work)} && test -s {shlex.quote('models/' + spec)}",
            timeout=15,
        )
        if verify.returncode != 0:
            raise RuntimeError(f"{node.name}: download completed but {spec} is missing")
        print(f"  {node.name}: Qwen-Image {label} ready.", flush=True)

    print(f"  {node.name}: installing official Qwen-Image-2.1 workflows...", flush=True)
    workflow_script = f"""set -e
cd {shlex.quote(work)}
curl -fL --retry 4 --retry-delay 3 https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/image_qwen_image_2_1_t2i.json -o assets/workflows/qwen-image-2.1-t2i.json
curl -fL --retry 4 --retry-delay 3 https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/image_qwen_image_2_1_image_edit.json -o assets/workflows/qwen-image-2.1-edit.json
test -s assets/workflows/qwen-image-2.1-t2i.json
test -s assets/workflows/qwen-image-2.1-edit.json
"""
    p = ex.command(workflow_script, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(
            f"{node.name}: Qwen-Image workflow install failed: {(p.stderr or p.stdout)[-5000:]}"
        )

    # Restart once after model/workflow installation so loader dropdowns refresh.
    print(f"  {node.name}: restarting ComfyUI to refresh Qwen-Image models/workflows...", flush=True)
    p = ex.command("docker restart comfyui", timeout=180)
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: could not restart ComfyUI after Qwen asset install")
    host = node.management_ip or "127.0.0.1"
    if not _wait_http(node, f"http://{host}:8188", 900, "comfyui"):
        raise RuntimeError(f"{node.name}: ComfyUI did not return after Qwen asset install")
    if not _comfy_has_node(node, "TextEncodeQwenImage21"):
        raise RuntimeError(f"{node.name}: TextEncodeQwenImage21 disappeared after restart")

    result.workload = "qwen-image21-comfyui"
    result.models = [QWEN_IMAGE]
    result.containers = [{"node": node.name, "name": "comfyui", "image": qwen_image_runtime or "comfyui"}]
    result.notes = [
        "Qwen-Image-2.1 native node verified.",
        (f"ComfyUI upstream revision: {qwen_comfy_ref}" if qwen_comfy_ref else "Existing ComfyUI already exposed TextEncodeQwenImage21."),
        "Official INT8 ConvRot diffusion/text-encoder files and BF16 VAE verified.",
        "Official text-to-image and image-edit workflow templates installed.",
    ]
    return result

