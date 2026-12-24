from __future__ import annotations

import os
import shlex
import subprocess
import time
from pathlib import Path

from .config import load_config, load_secrets, save_secrets
from .executor import Node, Executor, nodes_from_config as _nodes
from .native_workloads import VLLM_IMAGE, QWEN_MODEL, stop_known_gpu_workloads, ensure_docker
from .backend_versions import image, capture_digest
from .paths import LOG_DIR, ROOT, ensure_dirs
from .registry import Registry
from .util import secret_token
from .workers import bootstrap_all

RUN_CLUSTER_URL = "https://raw.githubusercontent.com/vllm-project/vllm/refs/heads/main/examples/ray_serving/run_cluster.sh"
TRTLLM_IMAGE = image("tensorrt_llm_image")
TRTLLM_MODEL = "nvidia/Qwen3-235B-A22B-FP4"


def _controller(nodes):
    return next((n for n in nodes if n.local or n.role == "controller"), nodes[0])


def _api_key():
    sec = load_secrets()
    if not sec.get("vllm_api_key"):
        sec["vllm_api_key"] = secret_token(24)
        save_secrets(sec)
    return sec["vllm_api_key"]


def _hf_token():
    return load_secrets().get("hf_token", "")


def _cluster_env(node: Node, head_ip: str):
    iface = node.connectx_interface
    lip = node.cluster_ip
    if not iface or not lip:
        raise RuntimeError(f"{node.name}: ConnectX interface/IP is missing. Run dgx-spark pair verify.")
    return [
        ("VLLM_HOST_IP", lip),
        ("UCX_NET_DEVICES", iface),
        ("NCCL_SOCKET_IFNAME", iface),
        ("OMPI_MCA_btl_tcp_if_include", iface),
        ("GLOO_SOCKET_IFNAME", iface),
        ("TP_SOCKET_IFNAME", iface),
        ("RAY_memory_monitor_refresh_ms", "0"),
        ("MASTER_ADDR", head_ip),
    ]


def _prepare_vllm_node(node: Node, model: str):
    ensure_docker(node)
    ex = Executor(node)
    cmd = f'''set -e
mkdir -p "$HOME/.local/share/dgx-spark-command-center/runtime/vllm" "$HOME/.cache/huggingface" "$HOME/.cache/vllm" "$HOME/.triton"
cd "$HOME/.local/share/dgx-spark-command-center/runtime/vllm"
curl -fsSL {shlex.quote(RUN_CLUSTER_URL)} -o run_cluster.sh
chmod +x run_cluster.sh
if ! grep -q "pip install -q --root-user-action=ignore" run_cluster.sh; then
  sed -i 's|^RAY_START_CMD="ray start|RAY_START_CMD="pip install -q --root-user-action=ignore '\''ray[default]>=2.9'\'' \\&\\& ray start|' run_cluster.sh || true
fi
docker pull {shlex.quote(VLLM_IMAGE)}
'''
    p = ex.command(cmd, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: vLLM preparation failed: {(p.stderr or p.stdout)[-3000:]}")
    capture_digest(node, "vllm_image", VLLM_IMAGE)
    token = _hf_token()
    env = f"-e HF_TOKEN={shlex.quote(token)} " if token else ""
    dl = (
        f"docker run --rm {env}-e MODEL={shlex.quote(model)} "
        '-v "$HOME/.cache/huggingface:/root/.cache/huggingface" '
        f"--entrypoint /bin/bash {shlex.quote(VLLM_IMAGE)} -lc 'hf download \"$MODEL\"'"
    )
    p = ex.command(dl, timeout=7200)
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: model download failed: {(p.stderr or p.stdout)[-3000:]}")


def _ray_container(node: Node):
    p = Executor(node).command("docker ps --format '{{.Names}}' | grep -E '^node-[0-9]+$' | head -1 || true", timeout=15)
    return p.stdout.strip()


def _start_ray_node(node: Node, head: Node, is_head: bool):
    ex = Executor(node)
    runtime = '$HOME/.local/share/dgx-spark-command-center/runtime/vllm'
    session = "dgxcc-ray-head" if is_head else "dgxcc-ray-worker"
    ex.command(f"tmux kill-session -t {session} 2>/dev/null || true", timeout=10)
    # Remove old Ray node containers left by previous profile.
    p = ex.command("docker ps -a --format '{{.Names}}' | grep -E '^node-[0-9]+$' || true", timeout=15)
    for name in p.stdout.splitlines():
        ex.command(f"docker rm -f {shlex.quote(name)} >/dev/null 2>&1 || true", timeout=60)
    env_parts = []
    for k, v in _cluster_env(node, head.cluster_ip):
        env_parts += ["-e", f"{k}={v}"]
    env_string = " ".join(shlex.quote(x) for x in env_parts)
    mode = "--head" if is_head else "--worker"
    address = node.cluster_ip if is_head else head.cluster_ip
    command = (
        f"cd {runtime} && bash run_cluster.sh {shlex.quote(VLLM_IMAGE)} {shlex.quote(address)} {mode} "
        '"$HOME/.cache/huggingface" '
        '-v "$HOME/.cache/vllm:/root/.cache/vllm" '
        '-v "$HOME/.triton:/root/.triton" '
        f"{env_string}"
    )
    p = ex.command(f"tmux new-session -d -s {session} {shlex.quote(command)}", timeout=30)
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: failed to start Ray tmux session: {(p.stderr or p.stdout).strip()}")
    for _ in range(60):
        if _ray_container(node):
            return
        time.sleep(1)
    logs = ex.command(f"tmux capture-pane -pt {session} -S -100 2>/dev/null || true", timeout=10)
    raise RuntimeError(f"{node.name}: Ray node did not start.\n{logs.stdout[-4000:]}")


def _ray_gpu_count(head: Node):
    container = _ray_container(head)
    if not container:
        return 0
    p = Executor(head).command(
        f"docker exec {shlex.quote(container)} python3 -c \"import ray; ray.init(address='auto'); print(int(ray.cluster_resources().get('GPU',0)))\"",
        timeout=30,
    )
    try:
        return int(p.stdout.strip().splitlines()[-1])
    except Exception:
        return 0


def install_vllm_cluster(model=QWEN_MODEL, selected_nodes: list[Node] | None = None, *, replace=True):
    cfg = load_config()
    nodes = selected_nodes or _nodes(cfg)
    if len(nodes) not in {2, 4}:
        raise RuntimeError("Native Qwen TP cluster currently supports 2 or 4 one-GPU Sparks. Use the NVIDIA fabric playbook for other node counts.")
    bootstrap_all(force=False, verbose=False)
    head = _controller(nodes)
    if not head.cluster_ip:
        raise RuntimeError("Controller ConnectX IP is missing. Run node pairing verification.")
    for node in nodes:
        if replace:
            stop_known_gpu_workloads(node)
        _prepare_vllm_node(node, model)
    _start_ray_node(head, head, True)
    for node in nodes:
        if node.name != head.name:
            _start_ray_node(node, head, False)
    deadline = time.time() + 300
    while time.time() < deadline:
        if _ray_gpu_count(head) >= len(nodes):
            break
        time.sleep(5)
    else:
        raise RuntimeError(f"Ray did not report {len(nodes)} GPUs within five minutes.")

    container = _ray_container(head)
    key = _api_key()
    tp = len(nodes)
    ex = Executor(head)
    ex.command("tmux kill-session -t dgxcc-vllm-api 2>/dev/null || true", timeout=10)
    serve = (
        f"docker exec -i {shlex.quote(container)} vllm serve {shlex.quote(model)} "
        f"--tensor-parallel-size {tp} --distributed-executor-backend ray "
        "--max-model-len 65536 --gpu-memory-utilization 0.70 --max-num-seqs 4 "
        "--host 0.0.0.0 --port 8000 --reasoning-parser qwen3 "
        "--enable-auto-tool-choice --tool-call-parser qwen3_coder "
        f"--api-key {shlex.quote(key)}"
    )
    p = ex.command(f"tmux new-session -d -s dgxcc-vllm-api {shlex.quote(serve)}", timeout=30)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())
    deadline = time.time() + 2700
    while time.time() < deadline:
        if ex.command("curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1", timeout=8).returncode == 0:
            break
        if ex.command("tmux has-session -t dgxcc-vllm-api 2>/dev/null", timeout=5).returncode != 0:
            logs = ex.command("tmux capture-pane -pt dgxcc-vllm-api -S -150 2>/dev/null || true", timeout=10)
            raise RuntimeError("Distributed vLLM exited during startup:\n" + logs.stdout[-5000:])
        time.sleep(10)
    else:
        raise RuntimeError("Distributed vLLM did not become healthy within 45 minutes.")

    reg = Registry()
    rec = {
        "type": "native-v4-distributed",
        "workload_id": "qwen38-vllm-cluster",
        "node": head.name,
        "nodes": [n.name for n in nodes],
        "containers": [{"node": n.name, "name": _ray_container(n), "image": VLLM_IMAGE} for n in nodes],
        "models": [model],
        "endpoint": f"http://{head.management_ip}:8000/v1",
        "distributed": {"backend": "ray", "tp": tp},
        "capabilities": ["chat", "coding", "vision", "reasoning", "tools"],
    }
    reg.install("qwen38-vllm-cluster@cluster", rec)
    reg.model_ref(model, "qwen38-vllm-cluster@cluster", node="cluster")
    return rec


def stop_vllm_cluster(nodes: list[Node] | None = None):
    nodes = nodes or _nodes()
    for node in nodes:
        ex = Executor(node)
        for session in ("dgxcc-vllm-api", "dgxcc-ray-head", "dgxcc-ray-worker"):
            ex.command(f"tmux kill-session -t {session} 2>/dev/null || true", timeout=10)
        p = ex.command("docker ps -a --format '{{.Names}}' | grep -E '^node-[0-9]+$' || true", timeout=15)
        for name in p.stdout.splitlines():
            ex.command(f"docker rm -f {shlex.quote(name)} >/dev/null 2>&1 || true", timeout=90)


def _start_trt_container(node: Node):
    ensure_docker(node)
    if not node.connectx_interface or not node.cluster_ip:
        raise RuntimeError(f"{node.name}: ConnectX settings are incomplete.")
    ex = Executor(node)
    stop_known_gpu_workloads(node)
    pull = ex.command(f"docker pull {shlex.quote(TRTLLM_IMAGE)}", timeout=2400)
    if pull.returncode != 0:
        raise RuntimeError(f"{node.name}: failed to pull {TRTLLM_IMAGE}: {(pull.stderr or pull.stdout)[-3000:]}")
    capture_digest(node, "tensorrt_llm_image", TRTLLM_IMAGE)
    ex.command("docker rm -f trtllm-multinode >/dev/null 2>&1 || true", timeout=60)
    cmd = f'''docker run -d --name trtllm-multinode --gpus all --network host \
--ulimit memlock=-1 --ulimit stack=67108864 --device /dev/infiniband:/dev/infiniband \
-e UCX_NET_DEVICES={shlex.quote(node.connectx_interface)} \
-e NCCL_SOCKET_IFNAME={shlex.quote(node.connectx_interface)} \
-e OMPI_MCA_btl_tcp_if_include={shlex.quote(node.connectx_interface)} \
-e OMPI_MCA_orte_default_hostfile=/etc/openmpi-hostfile \
-e OMPI_MCA_rmaps_ppr_n_pernode=1 -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
-e CPATH=/usr/local/cuda/include -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
-v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$HOME/.ssh:/tmp/.ssh:ro" \
{shlex.quote(TRTLLM_IMAGE)} sh -c "curl -fsSL https://raw.githubusercontent.com/NVIDIA/dgx-spark-playbooks/refs/heads/main/nvidia/trt-llm/assets/trtllm-mn-entrypoint.sh | sh"'''
    p = ex.command(cmd, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"{node.name}: TensorRT-LLM container failed: {(p.stderr or p.stdout)[-3000:]}")


def install_trtllm_cluster(model=TRTLLM_MODEL, *, replace=True):
    nodes = _nodes()
    if len(nodes) != 2:
        raise RuntimeError("This curated TensorRT-LLM recipe is for exactly two DGX Sparks.")
    bootstrap_all(force=False, verbose=False)
    head = _controller(nodes)
    worker = next(n for n in nodes if n.name != head.name)
    token = _hf_token()
    if not token:
        raise RuntimeError("A Hugging Face token is required for this TensorRT-LLM recipe. Store it in Command Center secrets first.")
    for node in nodes:
        _start_trt_container(node)
    hostfile = f"{head.cluster_ip}\n{worker.cluster_ip}\n"
    ex = Executor(head)
    ex.command(f"printf %s {shlex.quote(hostfile)} > /tmp/dgxcc-openmpi-hostfile && docker cp /tmp/dgxcc-openmpi-hostfile trtllm-multinode:/etc/openmpi-hostfile", timeout=30)
    options = """print_iter_log: false
kv_cache_config:
  dtype: \"auto\"
  free_gpu_memory_fraction: 0.9
cuda_graph_config:
  enable_padding: true
"""
    ex.command(
        f"printf %s {shlex.quote(options)} > /tmp/dgxcc-trt.yml && docker cp /tmp/dgxcc-trt.yml trtllm-multinode:/tmp/extra-llm-api-config.yml",
        timeout=30,
    )
    # Verify MPI before downloading/serving.
    p = ex.command("docker exec trtllm-multinode mpirun hostname", timeout=90)
    if p.returncode != 0:
        raise RuntimeError("MPI cannot see both Sparks: " + (p.stderr or p.stdout)[-3000:])
    dl = (
        f"docker exec -e MODEL={shlex.quote(model)} -e HF_TOKEN={shlex.quote(token)} trtllm-multinode "
        "bash -lc 'mpirun -x HF_TOKEN bash -lc \"hf download \\\"$MODEL\\\"\"'"
    )
    p = ex.command(dl, timeout=10800)
    if p.returncode != 0:
        raise RuntimeError("TensorRT-LLM model download failed: " + (p.stderr or p.stdout)[-4000:])
    ex.command("tmux kill-session -t dgxcc-trtllm-api 2>/dev/null || true", timeout=10)
    serve_inner = (
        f"mpirun -x HF_TOKEN -x TRITON_PTXAS_PATH trtllm-llmapi-launch trtllm-serve {shlex.quote(model)} "
        "--tp_size 2 --backend pytorch --max_num_tokens 32768 --max_batch_size 4 "
        "--extra_llm_api_options /tmp/extra-llm-api-config.yml --port 8355"
    )
    command = f"docker exec -e HF_TOKEN={shlex.quote(token)} trtllm-multinode bash -lc {shlex.quote(serve_inner)}"
    p = ex.command(f"tmux new-session -d -s dgxcc-trtllm-api {shlex.quote(command)}", timeout=30)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())
    deadline = time.time() + 3600
    while time.time() < deadline:
        if ex.command("curl -fsS --max-time 4 http://127.0.0.1:8355/v1/models >/dev/null 2>&1", timeout=10).returncode == 0:
            break
        time.sleep(15)
    else:
        raise RuntimeError("TensorRT-LLM API did not become ready within 60 minutes.")
    reg = Registry()
    rec = {
        "type": "native-v4-distributed",
        "workload_id": "qwen3-235b-trtllm",
        "node": head.name,
        "nodes": [n.name for n in nodes],
        "containers": [{"node": n.name, "name": "trtllm-multinode", "image": TRTLLM_IMAGE} for n in nodes],
        "models": [model],
        "endpoint": f"http://{head.management_ip}:8355/v1",
        "distributed": {"backend": "tensorrt-llm", "tp": 2},
        "capabilities": ["chat", "large_llm", "reasoning"],
    }
    reg.install("qwen3-235b-trtllm@cluster", rec)
    reg.model_ref(model, "qwen3-235b-trtllm@cluster", node="cluster")
    return rec


def stop_trtllm_cluster():
    for node in _nodes():
        ex = Executor(node)
        ex.command("tmux kill-session -t dgxcc-trtllm-api 2>/dev/null || true", timeout=10)
        ex.command("docker rm -f trtllm-multinode >/dev/null 2>&1 || true", timeout=120)


def _run_recipe(script: str, *args: str, timeout: int = 1800):
    """Run a bundled two-Spark recipe on the controller, logging to a file."""
    ensure_dirs()
    path = ROOT / "recipes" / Path(script).name
    log = LOG_DIR / f"recipe-{path.name}.log"
    # Secrets go through the environment, never the command line.
    env = dict(os.environ, QWEN_SPARK_API_KEY=_api_key())
    pair_key = Path.home() / ".ssh" / "dgxcc_ed25519"
    if pair_key.exists():
        env["QWEN_SPARK_KEY"] = str(pair_key)
    if _hf_token():
        env["HF_TOKEN"] = _hf_token()
    with open(log, "w", encoding="utf-8") as out:
        os.chmod(log, 0o600)
        p = subprocess.run(["bash", str(path), *args], stdin=subprocess.DEVNULL, stdout=out,
                           stderr=subprocess.STDOUT, env=env, timeout=timeout)
    if p.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"{path.name} {args[0]} failed. Full log: {log}\n{tail}")


def install_recipe_cluster(manifest: dict):
    recipe = manifest["recipe"]
    nodes = _nodes()
    if len(nodes) != 2:
        raise RuntimeError("This recipe is for exactly two DGX Sparks.")
    head = _controller(nodes)
    worker = next(n for n in nodes if n.name != head.name)
    for node in nodes:
        stop_known_gpu_workloads(node)
    target = f"{worker.ssh_user}@{worker.management_ip}"
    _run_recipe(recipe["script"], *(a.replace("{worker}", target) for a in recipe["install"]), timeout=12 * 3600)
    names = [{"name": x} for x in recipe.get("containers") or []]
    if recipe.get("unit"):
        names.append({"name": recipe["unit"], "unit": True})
    rec = {
        "type": "native-v4-distributed",
        "workload_id": manifest["id"],
        "node": head.name,
        "nodes": [n.name for n in nodes],
        "containers": [{"node": n.name, **item} for n in nodes for item in names],
        # The gateway sends this name upstream, so it is the served one.
        "models": [recipe["served_model"]],
        "external_models": True,
        "endpoint": f"http://{head.management_ip}:{int(recipe['port'])}/v1",
        "distributed": {"backend": "recipe", "script": recipe["script"], "tp": 2,
                        "start": recipe.get("start") or recipe["install"]},
        "capabilities": list(manifest.get("capabilities") or []),
    }
    Registry().install(f"{manifest['id']}@cluster", rec)
    return rec


def stop_distributed(rec: dict, nodes: list[Node], *, remove=False):
    """Stop whichever engine runs this record. Returns a message."""
    distributed = rec.get("distributed") or {}
    backend = distributed.get("backend")
    if backend == "ray":
        stop_vllm_cluster(nodes)
        return "Stopped distributed Ray/vLLM cluster"
    if backend == "tensorrt-llm":
        stop_trtllm_cluster()
        return "Stopped TensorRT-LLM cluster"
    if backend == "recipe":
        _run_recipe(distributed["script"], "remove" if remove else "stop")
        return "Removed the two-Spark recipe containers" if remove else "Stopped the two-Spark recipe"
    raise RuntimeError(f"Unknown distributed backend {backend!r}")
