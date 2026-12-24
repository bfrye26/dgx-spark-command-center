from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import load_config
from .executor import Node, nodes_from_config as _nodes
from .manifests import Catalog
from .native_workloads import PAIR_WORKLOADS, known_gpu_workloads, stop_known_gpu_workloads
from .planner import plan_install
from .registry import Registry
from .record_utils import canonical_container_records
from .workers import bootstrap_all
from .workloads import WorkloadManager

AUTO_PROFILES = {
    "single-general",
    "two-spark-cluster-llm",
    "two-spark-split",
    "two-spark-image-farm",
    "two-spark-video-farm",
    "two-spark-large-llm",
    "multi-spark-fabric",
}


def is_automatic(profile_id: str) -> bool:
    return profile_id in AUTO_PROFILES or bool(Catalog().profiles.get(profile_id, {}).get("automatic"))


def _desired(profile_id: str, nodes: list[Node], creative_choice: str | None = None):
    if profile_id == "single-general":
        return [{"node": nodes[0].name, "workload": "qwen38-vllm-single"}]
    if profile_id == "two-spark-cluster-llm":
        return [{"node": "cluster", "workload": "qwen38-vllm-cluster"}]
    if profile_id == "two-spark-large-llm":
        return [{"node": "cluster", "workload": "qwen3-235b-trtllm"}]
    if profile_id == "two-spark-image-farm":
        return [{"node": n.name, "workload": "qwen-image21-comfyui"} for n in nodes]
    if profile_id == "two-spark-video-farm":
        return [{"node": n.name, "workload": "wan22-t2v-omni"} for n in nodes]
    if profile_id == "two-spark-split":
        choice = creative_choice or "comfyui"
        creative = {
            "comfyui": "nvidia-comfyui",
            "qwen-image": "qwen-image21-omni",
            "qwen-image-comfy": "qwen-image21-comfyui",
            "wan-t2v": "wan22-t2v-omni",
            "wan-i2v": "wan22-i2v-omni",
            "idle": None,
        }.get(choice, "nvidia-comfyui")
        out = [{"node": nodes[0].name, "workload": "qwen38-vllm-single"}]
        if creative:
            out.append({"node": nodes[1].name, "workload": creative})
        else:
            out.append({"node": nodes[1].name, "workload": None})
        return out
    if profile_id == "multi-spark-fabric":
        # A four-node cluster can use the native TP=4 path. For other 3+ counts,
        # use a balanced appliance profile: controller LLM plus independent image workers.
        if len(nodes) == 4:
            return [{"node": "cluster", "workload": "qwen38-vllm-cluster"}]
        out = [{"node": nodes[0].name, "workload": "qwen38-vllm-single"}]
        out.extend({"node": n.name, "workload": "qwen-image21-comfyui"} for n in nodes[1:])
        return out
    # Newer profiles say it all in their manifest: "automatic": true, and one
    # assignment per Spark, or a single one with "node": "cluster".
    profile = Catalog().profiles.get(profile_id) or {}
    if profile.get("automatic"):
        assignments = profile["assignments"]
        if assignments[0].get("node") == "cluster":
            return [{"node": "cluster", "workload": assignments[0]["workload"]}]
        return [{"node": n.name, "workload": a.get("workload")} for n, a in zip(nodes, assignments)]
    raise RuntimeError(f"No automatic deployment mapping exists for {profile_id}")


def transition_plan(profile_id: str, *, creative_choice: str | None = None):
    cfg = load_config()
    nodes = _nodes(cfg)
    if not nodes:
        raise RuntimeError("No Sparks are configured")
    if profile_id.startswith("two-spark-") and len(nodes) != 2:
        raise RuntimeError("This profile requires exactly two Sparks")
    cat = Catalog()
    desired = _desired(profile_id, nodes, creative_choice)
    plan = {
        "profile": profile_id,
        "cluster_size": len(nodes),
        "changes": [],
        "downloads_estimated_gb": 0.0,
        "warnings": [],
    }
    by_name = {n.name: n for n in nodes}
    for assignment in desired:
        target = assignment["workload"]
        node_name = assignment["node"]
        if node_name == "cluster":
            manifest = cat.workloads[target]
            plan["changes"].append({
                "node": "all selected Sparks",
                "current": {n.name: known_gpu_workloads(n) for n in nodes},
                "target": target,
                "distributed": True,
            })
            for n in nodes:
                p = plan_install(manifest, n, cluster_size=len(nodes))
                plan["downloads_estimated_gb"] += p.disk_required_gb
                plan["warnings"].extend(p.warnings)
            continue
        node = by_name[node_name]
        current = known_gpu_workloads(node)
        if target:
            manifest = cat.workloads[target]
            p = plan_install(manifest, node, cluster_size=len(nodes))
            plan["downloads_estimated_gb"] += p.disk_required_gb
            plan["warnings"].extend(p.warnings)
        plan["changes"].append({
            "node": node_name,
            "current": current,
            "target": target or "idle",
            "distributed": False,
        })
    # Deduplicate warnings while preserving order.
    plan["warnings"] = list(dict.fromkeys(plan["warnings"]))
    return plan


def _print_plan(plan):
    print("\nProfile deployment plan")
    print("=" * 88)
    for change in plan["changes"]:
        print(change["node"])
        current = change["current"]
        if isinstance(current, dict):
            print("  Current:")
            for node, workloads in current.items():
                print(f"    {node}: {', '.join(workloads) if workloads else 'idle'}")
        else:
            print(f"  Current: {', '.join(current) if current else 'idle'}")
        print(f"  Target:  {change['target']}")
    print(f"Estimated downloads before cache reuse: {plan['downloads_estimated_gb']:.0f} GB")
    for warning in plan["warnings"]:
        print("  WARNING:", warning)
    print("=" * 88)


def _snapshot(reg: Registry):
    return copy.deepcopy(reg.state)


def _restore_previous(snapshot, cfg, runtime_before=None):
    """Best-effort rollback by clearing the failed target state and reinstalling recorded native workloads."""
    # Remove/stop known GPU workloads created by the failed transition first,
    # including nodes that were previously idle.
    for node in _nodes(cfg):
        try:
            stop_known_gpu_workloads(node)
        except Exception:
            pass
    reg = Registry()
    reg.state = copy.deepcopy(snapshot)
    reg.save()
    cat = Catalog()
    wm = WorkloadManager(cfg, reg)
    seen = set()
    messages = []
    installations = snapshot.get("installations", {})
    if not isinstance(installations, dict):
        installations = {}
    runtime_before = runtime_before or {}
    if runtime_before and not any(runtime_before.values()):
        messages.append("Previous runtime state was idle on all Sparks; rollback leaves them idle.")
        reg.state["active_profile"] = snapshot.get("active_profile")
        reg.save()
        return messages
    for key, rec in installations.items():
        if not isinstance(rec, dict):
            messages.append(f"Rollback skipped malformed registry record {key!r}; the registry loader will quarantine it on next load.")
            continue
        wid = rec.get("workload_id")
        containers = canonical_container_records(rec, cfg)
        first_container = containers[0] if containers else {}
        node_name = rec.get("node") or first_container.get("node")
        is_cluster_record = bool(rec.get("distributed") or "@cluster" in key)
        if runtime_before:
            if is_cluster_record:
                had_distributed = any(
                    any(str(name).startswith("node-") or name in PAIR_WORKLOADS for name in workloads)
                    for workloads in runtime_before.values()
                )
                if not had_distributed:
                    continue
            elif not node_name or not runtime_before.get(node_name):
                continue
        identity = (wid, "cluster" if is_cluster_record else node_name)
        if not wid or identity in seen:
            continue
        if rec.get("type", "").startswith("legacy"):
            continue
        manifest = cat.workloads.get(wid)
        if not manifest:
            continue
        seen.add(identity)
        try:
            if rec.get("distributed") or "@cluster" in key:
                messages.extend(wm.install(manifest, None, replace=True) or [])
            else:
                messages.extend(wm.install(manifest, node_name, replace=True) or [])
        except Exception as exc:
            messages.append(f"Rollback could not restore {wid}: {exc}")
    reg.state["active_profile"] = snapshot.get("active_profile")
    reg.save()
    return messages


def deploy_profile(profile_id: str, *, creative_choice: str | None = None, confirm=True, rollback=True):
    cfg = load_config()
    nodes = _nodes(cfg)
    if not nodes:
        raise RuntimeError("No Sparks are configured")
    print("\nEnsuring all paired workers are controller-managed...")
    failures = [err for _, _, err in bootstrap_all(force=False, verbose=True) if err]
    if failures:
        raise RuntimeError("Worker bootstrap failed: " + "; ".join(failures))

    if profile_id == "two-spark-split" and creative_choice is None and confirm:
        print("\nWhat should Spark 2 run?")
        print("1) ComfyUI base")
        print("2) Qwen-Image-2.1 API (vLLM-Omni capability check)")
        print("3) Qwen-Image-2.1 in ComfyUI")
        print("4) Wan 2.2 text-to-video API")
        print("5) Wan 2.2 image-to-video API")
        print("6) Idle")
        raw = input("Choose [1]: ").strip() or "1"
        creative_choice = {"1":"comfyui","2":"qwen-image","3":"qwen-image-comfy","4":"wan-t2v","5":"wan-i2v","6":"idle"}.get(raw, "comfyui")

    plan = transition_plan(profile_id, creative_choice=creative_choice)
    _print_plan(plan)
    if confirm and input("Apply these changes with rollback protection? [Y/n]: ").strip().lower() == "n":
        return []

    reg = Registry()
    snapshot = _snapshot(reg)
    runtime_before = {node.name: known_gpu_workloads(node) for node in nodes}
    cat = Catalog()
    wm = WorkloadManager(cfg, reg)
    desired = _desired(profile_id, nodes, creative_choice)
    endpoints = []
    try:
        # Stop nodes that should become idle first. Other installers use replace=True.
        by_name = {n.name: n for n in nodes}
        for item in desired:
            if item["node"] != "cluster" and not item["workload"]:
                stop_known_gpu_workloads(by_name[item["node"]])

        install_items = [item for item in desired if item.get("workload")]
        independent = [item for item in install_items if item["node"] != "cluster"]
        distributed = [item for item in install_items if item["node"] == "cluster"]

        # Independent farm/split assignments should begin together so both Sparks
        # download/load concurrently rather than waiting up to 45 minutes per node.
        if len(independent) > 1:
            print(f"\nStarting {len(independent)} independent Spark workload(s) in parallel...")
            with ThreadPoolExecutor(max_workers=len(independent)) as pool:
                future_map = {}
                for item in independent:
                    manifest = cat.workloads[item["workload"]]
                    future = pool.submit(wm.install, manifest, item["node"], replace=True)
                    future_map[future] = item
                for future in as_completed(future_map):
                    item = future_map[future]
                    msgs = future.result()
                    print(f"\n{item['node']}: deployment step completed")
                    for msg in msgs or []:
                        print(f"  {msg}")
                        if "Endpoint:" in msg or "Open:" in msg:
                            endpoints.append(msg)
        else:
            for item in independent:
                manifest = cat.workloads[item["workload"]]
                msgs = wm.install(manifest, item["node"], replace=True)
                for msg in msgs or []:
                    if "Endpoint:" in msg or "Open:" in msg:
                        endpoints.append(msg)

        for item in distributed:
            manifest = cat.workloads[item["workload"]]
            msgs = wm.install(manifest, None, replace=True)
            for msg in msgs or []:
                if "Endpoint:" in msg or "Open:" in msg:
                    endpoints.append(msg)
        reg.set_profile(profile_id)
        reg.event("profile_deploy", {"profile": profile_id, "creative_choice": creative_choice, "plan": plan})
        return endpoints
    except Exception as exc:
        original_error = exc
        print(f"\nProfile deployment encountered an error before rollback: {original_error}")
        try:
            reg.event("profile_deploy_failed", {"profile": profile_id, "error": str(original_error)})
        except Exception as event_exc:
            print(f"  Warning: could not record failure metadata: {event_exc}")
        if rollback:
            print("Profile deployment failed. Attempting rollback to the previous recorded state...")
            try:
                for msg in _restore_previous(snapshot, cfg, runtime_before=runtime_before):
                    print("  ", msg)
            except Exception as rollback_exc:
                print(f"  Rollback also encountered an error: {rollback_exc}")
                print("  The original deployment error is preserved below.")
        raise original_error
