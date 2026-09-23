from __future__ import annotations

from typing import Any


def canonical_container_records(rec: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Return safe {name,node,...} container records for current and early V4 state.

    Early V4 monitoring records stored ``containers`` as a list of strings,
    while workload code later assumed a list of mappings.  This adapter is
    deliberately non-destructive: it interprets both shapes without rewriting
    the user's registry just to render status.
    """
    if not isinstance(rec, dict):
        return []
    raw = rec.get("containers") or []
    if isinstance(raw, (str, dict)):
        raw = [raw]
    elif not isinstance(raw, (list, tuple)):
        return []

    cluster = cfg.get("cluster", {}) if isinstance(cfg, dict) else {}
    controller = str(cluster.get("controller") or "")
    recorded_nodes = rec.get("nodes") or []
    if isinstance(recorded_nodes, str):
        recorded_nodes = [recorded_nodes]
    elif not isinstance(recorded_nodes, (list, tuple)):
        recorded_nodes = []
    recorded_nodes = [str(x) for x in recorded_nodes if x]
    fallback_node = str(rec.get("node") or controller or (recorded_nodes[0] if recorded_nodes else ""))

    containers: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(item: dict[str, Any]):
        name = str(item.get("name") or "").strip()
        node = str(item.get("node") or fallback_node or "").strip()
        if not name:
            return
        key = (node, name)
        if key in seen:
            return
        seen.add(key)
        out = dict(item)
        out["name"] = name
        out["node"] = node
        containers.append(out)

    for item in raw:
        if isinstance(item, dict):
            add(item)
            continue
        if not isinstance(item, str) or not item.strip():
            continue
        name = item.strip()
        # Initial V4 monitoring state stored exporter names once even though
        # those exporters run on every recorded Spark.  Prometheus/Grafana
        # remain controller-local.
        if rec.get("type") == "monitoring" and name in {"dgx-dcgm-exporter", "dgx-node-exporter"}:
            targets = recorded_nodes or ([fallback_node] if fallback_node else [])
            for node in targets:
                add({"name": name, "node": node})
        else:
            add({"name": name, "node": fallback_node})
    return containers


def record_node(rec: dict[str, Any], cfg: dict[str, Any]) -> str:
    if not isinstance(rec, dict):
        return ""
    node = rec.get("node")
    if node:
        return str(node)
    containers = canonical_container_records(rec, cfg)
    if containers and containers[0].get("node"):
        return str(containers[0]["node"])
    nodes = rec.get("nodes") or []
    if isinstance(nodes, str):
        return nodes
    if isinstance(nodes, (list, tuple)) and nodes:
        return str(nodes[0])
    return str((cfg.get("cluster", {}) if isinstance(cfg, dict) else {}).get("controller") or "")
