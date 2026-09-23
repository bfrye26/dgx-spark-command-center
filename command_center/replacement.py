from __future__ import annotations

import copy

from .config import load_config, save_config
from .executor import Node
from .manifests import Catalog
from .registry import Registry
from .workers import bootstrap_worker
from .workloads import WorkloadManager
from .record_utils import canonical_container_records


def _nodes(cfg):
    user = cfg["cluster"].get("ssh_user", "")
    return [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]


def replacement_plan(old_name: str, new_name: str):
    cfg = load_config()
    nodes = {n.name: n for n in _nodes(cfg)}
    if old_name not in nodes or new_name not in nodes:
        raise RuntimeError("Both old and new nodes must already exist in the paired cluster configuration.")
    reg = Registry()
    workloads = []
    for key, rec in reg.state.get("installations", {}).items():
        node_names = set(rec.get("nodes", []))
        node = rec.get("node")
        if node:
            node_names.add(node)
        node_names.update(x.get("node") for x in canonical_container_records(rec, cfg) if x.get("node"))
        if old_name in node_names:
            workloads.append({"key": key, "workload": rec.get("workload_id"), "record": rec})
    return {
        "old": old_name,
        "new": new_name,
        "workloads": [{"key": x["key"], "workload": x["workload"]} for x in workloads],
        "active_profile": reg.state.get("active_profile"),
        "note": "Models are redownloaded only if missing on the replacement worker.",
    }


def replace_worker(old_name: str, new_name: str):
    cfg = load_config()
    nodes = {n.name: n for n in _nodes(cfg)}
    plan = replacement_plan(old_name, new_name)
    new_node = nodes[new_name]
    bootstrap_worker(new_node, force=True)

    reg = Registry()
    cat = Catalog()
    wm = WorkloadManager(cfg, reg)
    messages = []
    distributed_needed = False

    for item in plan["workloads"]:
        rec = item["record"]
        wid = item["workload"]
        if not wid:
            continue
        if rec.get("distributed") or len(rec.get("nodes", [])) > 1:
            distributed_needed = True
            continue
        manifest = cat.workloads.get(wid)
        if not manifest:
            messages.append(f"No manifest for {wid}; skipped.")
            continue
        messages.extend(wm.install(manifest, new_name, replace=True) or [])

    # Replace the old node entry with the new node where a logical slot matters.
    cluster_nodes = cfg["cluster"].get("nodes", [])
    old_idx = next((i for i, n in enumerate(cluster_nodes) if n.get("name") == old_name), None)
    new_idx = next((i for i, n in enumerate(cluster_nodes) if n.get("name") == new_name), None)
    if old_idx is not None and new_idx is not None and old_idx != new_idx:
        # Keep the newly paired node's network identity but inherit the old logical role.
        cluster_nodes[new_idx]["role"] = cluster_nodes[old_idx].get("role", "worker")
        if not cluster_nodes[old_idx].get("local"):
            cluster_nodes.pop(old_idx)
    cfg["cluster"]["nodes"] = cluster_nodes
    cfg["cluster"]["spark_count"] = len(cluster_nodes)
    save_config(cfg)

    if distributed_needed and plan.get("active_profile"):
        from .profile_deployer import deploy_profile
        messages.append("Reapplying active distributed profile after worker replacement...")
        messages.extend(deploy_profile(plan["active_profile"], confirm=False, rollback=True) or [])

    reg.event("worker_replace", {"old": old_name, "new": new_name, "profile": plan.get("active_profile")})
    return messages
