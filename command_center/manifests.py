from __future__ import annotations
import json
from .paths import ROOT

class Catalog:
    def __init__(self):
        self.workload_dir = ROOT / "manifests" / "workloads"
        self.profile_dir = ROOT / "manifests" / "profiles"
        self.errors: list[str] = []
        self.workloads = self._load_dir(self.workload_dir, "workload")
        self.profiles = self._load_dir(self.profile_dir, "profile")
        self._validate_references()

    def diagnostics(self):
        return {
            "root": str(ROOT),
            "workload_dir": str(self.workload_dir),
            "profile_dir": str(self.profile_dir),
            "workloads": len(self.workloads),
            "profiles": len(self.profiles),
            "errors": list(self.errors),
        }

    def _load_dir(self, path, kind):
        out = {}
        for f in sorted(path.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                self._validate_manifest(d, kind, f.name)
                ident = d["id"]
                if ident in out:
                    raise ValueError(f"duplicate id {ident!r}")
                d["_source"] = f.name
                out[ident] = d
            except Exception as exc:
                self.errors.append(f"{f}: {exc}")
        return out

    @staticmethod
    def _validate_manifest(data, kind, filename):
        if not isinstance(data, dict):
            raise ValueError("top level must be an object")
        required = {"id", "name"}
        if kind == "workload":
            required |= {"handler", "maturity", "models", "intents"}
        else:
            required |= {"min_sparks", "assignments"}
        missing = sorted(required - data.keys())
        if missing:
            raise ValueError(f"missing required fields: {', '.join(missing)}")
        if not isinstance(data["id"], str) or not data["id"].strip():
            raise ValueError("id must be a non-empty string")
        if kind == "workload":
            allowed = {
                "playbook", "docker", "native_qwen_single", "native_vllm",
                "native_omni", "native_comfyui", "native_qwen_comfyui",
                "native_vllm_cluster", "native_trtllm_cluster", "recipe_cluster", "script_recipe", "sparkdash",
            }
            if data["handler"] not in allowed:
                raise ValueError(f"unsupported handler {data['handler']!r}")
            if not isinstance(data["models"], list) or not isinstance(data["intents"], list):
                raise ValueError("models and intents must be arrays")
            runtime = data.get("runtime")
            if runtime is not None and not isinstance(runtime, dict):
                raise ValueError("runtime must be an object")
        elif not isinstance(data["assignments"], list):
            raise ValueError("assignments must be an array")

    def _validate_references(self):
        for profile in self.profiles.values():
            for assignment in profile.get("assignments") or []:
                workload = assignment.get("workload")
                if workload and workload not in self.workloads:
                    self.errors.append(
                        f"{profile.get('_source')}: unknown workload {workload!r}"
                    )

    def eligible_workloads(self, sparks, category=None):
        items = []
        for w in self.workloads.values():
            if category and w.get("category") != category:
                continue
            if sparks < int(w.get("min_sparks", 1)):
                continue
            # max_sparks describes how many nodes one instance may consume,
            # not the maximum size of the user's cluster. A one-Spark workload
            # remains valid inside a two/four-Spark cluster.
            cluster_max = w.get("cluster_max_sparks")
            if cluster_max is not None and sparks > int(cluster_max):
                continue
            items.append(w)
        maturity = {"verified": 0, "official": 1, "supported": 2, "candidate": 3, "experimental": 4}
        items.sort(key=lambda x: (maturity.get(x.get("maturity", ""), 9), x.get("name", "")))
        return items
