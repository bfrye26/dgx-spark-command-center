from __future__ import annotations
import shlex
from .executor import Node, Executor
from .native_workloads import (
    install_qwen_single, install_vllm, install_omni, install_comfyui, install_qwen_image_comfyui,
    stop_known_gpu_workloads, install_script_recipe,
)
from .cluster_engine import (
    install_vllm_cluster, install_trtllm_cluster, install_recipe_cluster, stop_distributed,
)
from .record_utils import canonical_container_records, record_node

class WorkloadManager:
    def __init__(self, cfg, registry):
        self.cfg = cfg
        self.registry = registry
        user = cfg["cluster"].get("ssh_user", "")
        self.nodes = [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]
        self.last_placement = None

    def node_by_name(self, name):
        for n in self.nodes:
            if n.name == name:
                return n
        raise KeyError(name)

    def controller_node(self):
        controller = self.cfg["cluster"].get("controller")
        for n in self.nodes:
            if n.name == controller:
                return n
        if not self.nodes:
            raise RuntimeError("No cluster configured.")
        return self.nodes[0]

    def install(self, manifest, node_name=None, replace=False):
        messages = self._install(manifest, node_name, replace)
        if manifest.get("handler") != "sparkdash":
            from .sparkdash import sync_if_installed
            sync_if_installed(self.cfg, self.registry)
        return messages

    def _install(self, manifest, node_name=None, replace=False):
        if manifest.get("handler") == "sparkdash":
            from .sparkdash import install as install_sparkdash
            return install_sparkdash(self.cfg, self.registry, self.controller_node())
        if not node_name and int(manifest.get("min_sparks", 1)) == 1 and manifest.get("handler") != "playbook":
            from .placement import place_workload
            decision = place_workload(manifest, self.cfg)
            selected = decision.get("selected")
            if not selected:
                raise RuntimeError("No reachable Spark is available for automatic placement")
            node_name = selected["node"]
            self.last_placement = decision
        if node_name:
            node = self.node_by_name(node_name)
            if not node.local:
                from .workers import bootstrap_worker
                bootstrap_worker(node, force=False)
        handler = manifest.get("handler")
        if handler == "playbook":
            return self._playbook_install(manifest, node_name)
        if handler == "docker":
            return self._docker_install(manifest, node_name)
        if handler == "native_qwen_single":
            return self._native_qwen_single(manifest, node_name, replace=replace)
        if handler == "native_vllm":
            return self._native_vllm(manifest, node_name, replace=replace)
        if handler == "native_omni":
            return self._native_omni(manifest, node_name, replace=replace)
        if handler == "native_comfyui":
            return self._native_comfyui(manifest, node_name, replace=replace)
        if handler == "native_qwen_comfyui":
            return self._native_qwen_comfyui(manifest, node_name, replace=replace)
        if handler == "native_vllm_cluster":
            return self._native_vllm_cluster(manifest)
        if handler == "native_trtllm_cluster":
            return self._native_trtllm_cluster(manifest)
        if handler == "script_recipe":
            node = self.node_by_name(node_name) if node_name else self.controller_node()
            result = install_script_recipe(node, manifest, stop_conflicts=replace)
            rec = result.registry_record()
            rec.update(workload_id=manifest["id"], capabilities=list(manifest.get("capabilities") or []), external_models=True)
            self.registry.install(f"{manifest['id']}@{node.name}", rec)
            return [f"{node.name}: {manifest['name']} is ready.", f"Endpoint: {result.endpoint}"]
        if handler == "recipe_cluster":
            rec = install_recipe_cluster(manifest)
            return [f"{manifest['name']} is ready.", f"Endpoint: {rec['endpoint']}"]
        raise RuntimeError(f"No handler for {manifest.get('id')}: {handler}")

    def remove(self, manifest, remove_models=False):
        workload_id = manifest["id"]
        matches = []
        for key, rec in self.registry.state.get("installations", {}).items():
            if not isinstance(rec, dict):
                continue
            if key == workload_id or rec.get("workload_id") == workload_id:
                matches.append((key, rec))
        if not matches:
            return [f"{workload_id}: not recorded as a managed V4 installation"]

        msgs = []
        for key, rec in matches:
            distributed = rec.get("distributed", {})
            if distributed:
                msgs.append(stop_distributed(rec, self.nodes, remove=True))
            if distributed:
                if remove_models:
                    for model in rec.get("models", []):
                        if key in self.registry.state.get("models", {}).get(model, {}).get("owners", []):
                            self.registry.model_unref(model, key)
                self.registry.remove(key)
                continue
            for item in canonical_container_records(rec, self.cfg):
                node = self.node_by_name(item["node"])
                Executor(node).command(
                    f"docker rm -f {shlex.quote(item['name'])} >/dev/null 2>&1 || true",
                    timeout=120,
                )
                msgs.append(f"{node.name}: removed {item['name']}")
            if remove_models:
                for model in rec.get("models", []):
                    entry = self.registry.state.get("models", {}).get(model, {})
                    if key in entry.get("owners", []):
                        self.registry.model_unref(model, key)
            self.registry.remove(key)
        return msgs

    def remove_instance(self, key, remove_models=False):
        rec = self.registry.state.get("installations", {}).get(key)
        if not isinstance(rec, dict):
            raise RuntimeError(f"{key} is not recorded as a valid workload record")
        messages = []
        if rec.get("type") == "monitoring":
            from .config import save_config
            from .monitoring import remove_monitoring
            messages.extend(remove_monitoring(self.nodes, self.controller_node()))
            self.cfg.setdefault("monitoring", {})["enabled"] = False
            save_config(self.cfg)
            self.registry.remove(key)
            return messages
        distributed = rec.get("distributed", {})
        if distributed:
            messages.append(stop_distributed(rec, self.nodes, remove=True))
        if distributed:
            if remove_models:
                for model in rec.get("models", []):
                    if key in self.registry.state.get("models", {}).get(model, {}).get("owners", []):
                        self.registry.model_unref(model, key)
            self.registry.remove(key)
            return messages
        for item in canonical_container_records(rec, self.cfg):
            node = self.node_by_name(item["node"])
            Executor(node).command(
                f"docker rm -f {shlex.quote(item['name'])} >/dev/null 2>&1 || true",
                timeout=120,
            )
            messages.append(f"{node.name}: removed {item['name']}")
        if remove_models:
            for model in rec.get("models", []):
                if key in self.registry.state.get("models", {}).get(model, {}).get("owners", []):
                    self.registry.model_unref(model, key)
        try:
            from .resources import release as release_resources
            release_resources(key)
        except Exception:
            pass
        self.registry.remove(key)
        return messages

    def control(self, ident, action):
        rec = self.registry.state["installations"].get(ident)
        if not isinstance(rec, dict):
            raise RuntimeError(f"{ident} is not recorded as a valid workload record")
        if rec.get("type") == "playbook":
            raise RuntimeError(
                "This entry is a prepared guided recipe, not a managed running service. "
                "Remove the recipe record or follow the recipe instructions to launch it manually."
            )
        if action not in {"start", "stop", "restart"}:
            raise RuntimeError("Unsupported action")
        if rec.get("type") == "monitoring":
            from .config import load_secrets, save_config
            from .monitoring import reconcile_monitoring, stop_monitoring
            controller = self.controller_node()
            if action == "stop":
                messages = stop_monitoring(self.nodes, controller)
            else:
                if action == "restart":
                    stop_monitoring(self.nodes, controller)
                messages = reconcile_monitoring(self.nodes, self.cfg, load_secrets(), controller)
                self.cfg.setdefault("monitoring", {})["enabled"] = True
                save_config(self.cfg)
            self.registry.event("workload_control", {"id": ident, "action": action})
            return messages
        distributed = rec.get("distributed", {})
        if distributed:
            from .manifests import Catalog
            manifest = Catalog().workloads.get(rec.get("workload_id"))
            if action == "stop":
                stop_distributed(rec, self.nodes)
                self.registry.event("workload_control", {"id": ident, "action": action})
                return [f"Stopped distributed workload {ident}"]
            if not manifest:
                raise RuntimeError("Distributed workload manifest is missing")
            if distributed.get("backend") == "recipe":
                from .cluster_engine import _run_recipe
                for node in self.nodes:
                    stop_known_gpu_workloads(node, preserve={c["name"] for c in rec.get("containers", [])})
                if action == "restart":
                    stop_distributed(rec, self.nodes)
                _run_recipe(distributed["script"], *distributed["start"], timeout=3600)
                self.registry.event("workload_control", {"id": ident, "action": action})
                return [f"{action.capitalize()}ed distributed workload {ident}"]
            if action == "restart":
                stop_distributed(rec, self.nodes)
            return self.install(manifest, None, replace=True)
        messages = []
        for item in canonical_container_records(rec, self.cfg):
            node = self.node_by_name(item["node"])
            name = item["name"]
            p = Executor(node).command(f"docker {action} {shlex.quote(name)}", timeout=180)
            if p.returncode != 0:
                raise RuntimeError((p.stderr or p.stdout).strip())
            messages.append(f"{node.name}: {action}ed {name}")
        if not canonical_container_records(rec, self.cfg):
            raise RuntimeError("This workload does not have managed containers")
        self.registry.event("workload_control", {"id": ident, "action": action})
        return messages

    def installed_status(self):
        """Return managed-service status without allowing legacy state to 500 the API.

        A single malformed or early-V4 installation record is represented as
        an error row rather than aborting the entire Workloads page.
        """
        out = []
        installations = self.registry.state.get("installations", {})
        if not isinstance(installations, dict):
            return out
        for ident, rec in installations.items():
            if not isinstance(rec, dict):
                continue
            try:
                if rec.get("type") == "playbook":
                    out.append({
                        "id": ident,
                        "instance": ident,
                        "name": rec.get("name") or rec.get("workload_id") or ident,
                        "workload_id": rec.get("workload_id"),
                        "node": record_node(rec, self.cfg) or None,
                        "endpoint": None,
                        "status": "prepared",
                        "kind": "recipe",
                        "path": rec.get("path"),
                        "capabilities": list(rec.get("capabilities") or []),
                        "actions": ["remove"],
                        "record": rec,
                        "containers": [],
                    })
                    continue
                declared = canonical_container_records(rec, self.cfg)
                containers = []
                for item in declared:
                    node_name = str(item.get("node") or "")
                    name = str(item.get("name") or "")
                    if not name:
                        continue
                    if not node_name:
                        containers.append({"node": "", "name": name, "status": "unknown node"})
                        continue
                    try:
                        node = self.node_by_name(node_name)
                        if item.get("unit"):
                            probe = f"systemctl --user is-active -q {shlex.quote(name)} && echo Up || echo stopped"
                        else:
                            probe = f"docker ps -a --filter name={shlex.quote(name)} --format '{{{{.Status}}}}'"
                        p = Executor(node).command(probe, timeout=15)
                        detail = p.stdout.strip() if p.returncode == 0 else (p.stderr or p.stdout).strip()
                        containers.append({
                            "node": node.name,
                            "name": name,
                            "status": detail or ("missing" if p.returncode == 0 else "unavailable"),
                        })
                    except Exception as exc:
                        containers.append({"node": node_name, "name": name, "status": f"error: {exc}"})
                states = [str(item.get("status", "")) for item in containers]
                if states and all(v.lower().startswith("up") for v in states):
                    status = "running"
                elif states and any(v.lower().startswith(("error", "unavailable", "unknown")) for v in states):
                    status = "degraded"
                elif states:
                    status = "stopped"
                else:
                    status = "recorded"
                out.append({
                    "id": ident,
                    "instance": ident,
                    "name": rec.get("name") or rec.get("workload_id") or ident,
                    "workload_id": rec.get("workload_id"),
                    "node": record_node(rec, self.cfg) or None,
                    "endpoint": rec.get("endpoint"),
                    "status": status,
                    "kind": "service",
                    "capabilities": list(rec.get("capabilities") or []),
                    "actions": (["start", "remove"] if status == "stopped" else ["stop", "restart", "remove"] if status == "running" else ["start", "stop", "restart", "remove"]),
                    "record": rec,
                    "containers": containers,
                })
            except Exception as exc:
                out.append({
                    "id": ident,
                    "instance": ident,
                    "name": rec.get("name") or rec.get("workload_id") or ident,
                    "workload_id": rec.get("workload_id"),
                    "node": record_node(rec, self.cfg) or None,
                    "endpoint": rec.get("endpoint"),
                    "status": "degraded",
                    "kind": "service",
                    "capabilities": list(rec.get("capabilities") or []),
                    "actions": ["start", "stop", "restart", "remove"],
                    "error": str(exc),
                    "record": rec,
                    "containers": [],
                })
        return out

    def _playbook_install(self, m, node_name):
        node = self.node_by_name(node_name) if node_name else self.controller_node()
        ex = Executor(node)
        base = "$HOME/dgx-spark-playbooks"
        path = m.get("playbook_path", "nvidia")
        cmd = (
            f"if [ -d {base}/.git ]; then git -C {base} pull --ff-only; "
            f"else git clone https://github.com/NVIDIA/dgx-spark-playbooks.git {base}; fi; "
            f"test -d {base}/{shlex.quote(path)}"
        )
        p = ex.command(cmd, timeout=420)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.strip())
        self.registry.install(m["id"], {
            "type": "playbook",
            "workload_id": m["id"],
            "node": node.name,
            "path": f"~/dgx-spark-playbooks/{path}",
            "models": list(m.get("models") or []),
            "capabilities": list(m.get("capabilities") or m.get("intents") or []),
            "external_models": True,
        })
        return [f"{node.name}: NVIDIA playbooks updated.", f"Recipe: ~/dgx-spark-playbooks/{path}"]

    def _native_qwen_single(self, m, node_name, replace=False):
        node = self.node_by_name(node_name) if node_name else self.controller_node()
        result = install_qwen_single(node, stop_conflicts=replace)
        key = f"{m['id']}@{node.name}"
        rec = result.registry_record()
        rec["workload_id"] = m["id"]
        rec["capabilities"] = list(m.get("capabilities") or m.get("intents") or [])
        self.registry.install(key, rec)
        for model in result.models:
            self.registry.model_ref(model, key, node=node.name)
        return [f"{node.name}: {m['name']} is ready.", f"Endpoint: {result.endpoint}"]

    def _native_vllm(self, m, node_name, replace=False):
        node = self.node_by_name(node_name) if node_name else self.controller_node()
        model = (m.get("models") or [None])[0]
        if not model:
            raise RuntimeError("The vLLM workload manifest does not declare a model")
        result = install_vllm(
            node,
            model,
            workload_id=m["id"],
            runtime=m.get("runtime") or {},
            stop_conflicts=replace,
        )
        key = f"{m['id']}@{node.name}"
        rec = result.registry_record()
        rec["workload_id"] = m["id"]
        rec["capabilities"] = list(m.get("capabilities") or m.get("intents") or [])
        self.registry.install(key, rec)
        for model_id in result.models:
            self.registry.model_ref(model_id, key, node=node.name)
        return [f"{node.name}: {m['name']} is ready.", f"Endpoint: {result.endpoint}"]

    def _native_omni(self, m, node_name, replace=False):
        node = self.node_by_name(node_name) if node_name else self.controller_node()
        kind = m.get("native_kind")
        model = (m.get("models") or [None])[0]
        if not model or kind not in {"qwen-image", "wan-t2v", "wan-i2v"}:
            raise RuntimeError("Invalid native Omni manifest")
        result = install_omni(node, model, kind, stop_conflicts=replace)
        key = f"{m['id']}@{node.name}"
        rec = result.registry_record()
        rec["workload_id"] = m["id"]
        rec["capabilities"] = list(m.get("capabilities") or m.get("intents") or [])
        self.registry.install(key, rec)
        for model_id in result.models:
            self.registry.model_ref(model_id, key, node=node.name)
        return [f"{node.name}: {m['name']} is ready.", f"Endpoint: {result.endpoint}"]

    def _native_comfyui(self, m, node_name, replace=False):
        node = self.node_by_name(node_name) if node_name else self.controller_node()
        result = install_comfyui(node, stop_conflicts=replace)
        key = f"{m['id']}@{node.name}"
        rec = result.registry_record()
        rec["workload_id"] = m["id"]
        rec["capabilities"] = list(m.get("capabilities") or m.get("intents") or [])
        self.registry.install(key, rec)
        return [f"{node.name}: ComfyUI is ready.", f"Open: {result.endpoint}"]


    def _native_qwen_comfyui(self, m, node_name, replace=False):
        node = self.node_by_name(node_name) if node_name else self.controller_node()
        result = install_qwen_image_comfyui(node, stop_conflicts=replace)
        key = f"{m['id']}@{node.name}"
        rec = result.registry_record(); rec["workload_id"] = m["id"]
        rec["capabilities"] = list(m.get("capabilities") or m.get("intents") or [])
        self.registry.install(key, rec)
        for model_id in result.models:
            self.registry.model_ref(model_id, key, node=node.name)
        return [f"{node.name}: Qwen-Image-2.1 ComfyUI is ready.", f"Open: {result.endpoint}"]

    def _native_vllm_cluster(self, m):
        rec = install_vllm_cluster((m.get("models") or ["Qwen/Qwen3.8-27B"])[0])
        return [f"Distributed vLLM is ready across {len(rec['nodes'])} Sparks.", f"Endpoint: {rec['endpoint']}"]

    def _native_trtllm_cluster(self, m):
        rec = install_trtllm_cluster((m.get("models") or ["nvidia/Qwen3-235B-A22B-FP4"])[0])
        return ["TensorRT-LLM cluster is ready.", f"Endpoint: {rec['endpoint']}"]

    def _docker_install(self, m, node_name):
        node = self.node_by_name(node_name) if node_name else self.controller_node()
        ex = Executor(node)
        image = m["docker"]["image"]
        name = m["docker"]["name"]
        args = m["docker"].get("args", "")
        cmd = (
            f"docker pull {shlex.quote(image)} && "
            f"docker rm -f {shlex.quote(name)} >/dev/null 2>&1 || true; "
            f"docker run -d --name {shlex.quote(name)} {args} {shlex.quote(image)}"
        )
        p = ex.command(cmd, timeout=1200)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.strip())
        self.registry.install(m["id"], {
            "type": "docker",
            "containers": [{"node": node.name, "name": name, "image": image}],
            "models": m.get("models", []),
        })
        return [f"{node.name}: started {name}"]
