from __future__ import annotations

from urllib.parse import urlparse


def _node_map(cfg: dict) -> dict[str, dict]:
    return {
        str(n.get("name") or ""): n
        for n in cfg.get("cluster", {}).get("nodes", [])
        if isinstance(n, dict) and n.get("name")
    }


def _endpoint_parts(endpoint: str) -> tuple[str, int | None, str, str]:
    try:
        parsed = urlparse(str(endpoint or ""))
    except Exception:
        return "", None, "", ""
    host = parsed.hostname or ""
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is None:
        port = 443 if parsed.scheme == "https" else 80 if parsed.scheme == "http" else None
    path = parsed.path or ""
    if parsed.query:
        path += "?" + parsed.query
    return host, port, path, parsed.scheme or "http"


def build_connection_info(cfg: dict, services: list[dict]) -> dict:
    """Build user-facing connection information without exposing secrets.

    The dashboard itself and gateway normally bind to loopback and are reached
    through the controller SSH tunnel. Managed AI services generally bind to a
    Spark management address, so both the direct LAN URL and a per-service SSH
    tunnel are exposed.
    """
    cluster = cfg.get("cluster", {})
    nodes = _node_map(cfg)
    controller_name = str(cluster.get("controller") or "")
    controller = nodes.get(controller_name) or (next(iter(nodes.values())) if nodes else {})
    ssh_user = str(cluster.get("ssh_user") or "")
    controller_ip = str(controller.get("management_ip") or "")

    web = cfg.get("web", {})
    gateway = cfg.get("gateway", {})
    web_port = int(web.get("port") or 8787)
    gateway_port = int(gateway.get("port") or 8788)

    result = {
        "controller": {
            "name": controller_name,
            "management_ip": controller_ip,
            "ssh_user": ssh_user,
            "dashboard_local_url": f"http://localhost:{web_port}",
            "gateway_local_url": f"http://localhost:{gateway_port}/v1",
            "tunnel_command": (
                f"ssh -N -L {web_port}:127.0.0.1:{web_port} "
                f"-L {gateway_port}:127.0.0.1:{gateway_port} {ssh_user}@{controller_ip}"
                if ssh_user and controller_ip else ""
            ),
        },
        "nodes": [],
        "services": [],
    }

    for node in nodes.values():
        ip = str(node.get("management_ip") or "")
        result["nodes"].append({
            "name": str(node.get("name") or ""),
            "management_ip": ip,
            "cluster_ip": str(node.get("cluster_ip") or ""),
            "ssh": f"ssh {ssh_user}@{ip}" if ssh_user and ip else "",
        })

    # Avoid local-port collisions when two Sparks expose the same service port.
    used_local_ports: set[int] = set()
    for row in services:
        endpoint = str(row.get("endpoint") or "").strip()
        if not endpoint:
            continue
        host, remote_port, path, scheme = _endpoint_parts(endpoint)
        node_name = str(row.get("node") or "")
        node = nodes.get(node_name)
        if not node and host:
            node = next((n for n in nodes.values() if str(n.get("management_ip") or "") == host), None)
            if node:
                node_name = str(node.get("name") or node_name)
        node_ip = str((node or {}).get("management_ip") or host)

        suggested = remote_port or 0
        if suggested:
            while suggested in used_local_ports:
                suggested += 1
            used_local_ports.add(suggested)

        local_url = ""
        tunnel = ""
        if remote_port and suggested:
            local_url = f"{scheme}://localhost:{suggested}{path}"
            if ssh_user and node_ip:
                # Use the endpoint host as seen from the Spark. This works for
                # services bound to either loopback or the management address.
                remote_host = host or "127.0.0.1"
                tunnel = (
                    f"ssh -N -L {suggested}:{remote_host}:{remote_port} "
                    f"{ssh_user}@{node_ip}"
                )

        result["services"].append({
            "instance": row.get("instance") or row.get("id"),
            "name": row.get("name") or row.get("workload_id") or row.get("instance"),
            "workload_id": row.get("workload_id"),
            "node": node_name,
            "management_ip": node_ip,
            "status": row.get("status"),
            "capabilities": list(row.get("capabilities") or []),
            "direct_url": endpoint,
            "port": remote_port,
            "local_port": suggested or None,
            "local_url": local_url,
            "tunnel_command": tunnel,
        })
    return result
