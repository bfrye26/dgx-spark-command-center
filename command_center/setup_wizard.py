from __future__ import annotations

import os
import socket
from pathlib import Path

from .config import load_config, save_config, load_secrets, save_secrets, import_legacy_config
from .executor import Node, Executor
from .paths import LEGACY_CONFIG
from .util import yes_no, choose, run
from .legacy_migration import scan_cluster, adopt, flattened
from .registry import Registry
from .pairing import controller_flow, detect_local
from . import __version__


def _default_management_ip():
    p = run(["bash", "-lc", "hostname -I | awk '{print $1}'"])
    return p.stdout.strip()


def _choose_topology(count: int) -> str:
    if count == 1:
        return "single"
    if count == 2:
        c = choose(
            "How are the Sparks connected?",
            [
                ("1", "Direct ConnectX/QSFP link"),
                ("2", "Network switch/fabric"),
                ("3", "Other / not sure"),
            ],
            "1",
        )
        return {"1": "direct-2", "2": "switch", "3": "other"}[c]
    c = choose(
        "Multi-Spark topology?",
        [
            ("1", "Switch/fabric (recommended for 3+)"),
            ("2", "Ring/direct links"),
            ("3", "Other / not sure"),
        ],
        "1",
    )
    return {"1": "switch", "2": "ring", "3": "other"}[c]


def _manual_nodes(cfg, count, topology, legacy_values):
    default_user = cfg["cluster"].get("ssh_user") or os.environ.get("USER", "")
    user = input(f"SSH username for Sparks [{default_user}]: ").strip() or default_user
    cfg["cluster"]["ssh_user"] = user

    old_nodes = cfg["cluster"].get("nodes", [])
    old_by_index = {i: n for i, n in enumerate(old_nodes)}
    nodes = []
    local_host = socket.gethostname()
    legacy_iface = legacy_values.get("MN_IF_NAME", "")
    legacy_head_ip = legacy_values.get("HEAD_NODE_IP", "")

    for i in range(count):
        old = old_by_index.get(i, {})
        print(f"\nSpark {i+1}")
        default_name = old.get("name") or (local_host if i == 0 else f"spark-{i+1}")
        node_name = input(f"  Name [{default_name}]: ").strip() or default_name

        default_ip = old.get("management_ip") or (_default_management_ip() if i == 0 else "")
        mgmt = input(f"  Management/LAN IP [{default_ip}]: ").strip() or default_ip

        default_cluster = old.get("cluster_ip") or (legacy_head_ip if i == 0 else "")
        cluster_ip = input(f"  ConnectX/cluster IP [{default_cluster}]: ").strip() or default_cluster

        default_iface = old.get("connectx_interface") or (legacy_iface if i == 0 else "")
        iface = input(f"  ConnectX interface [{default_iface}]: ").strip() or default_iface

        nodes.append({
            "name": node_name,
            "management_ip": mgmt,
            "cluster_ip": cluster_ip,
            "connectx_interface": iface,
            "role": "controller" if i == 0 else "worker",
            "ssh_user": user,
            "local": i == 0,
        })

    cfg["cluster"].update({
        "spark_count": count,
        "topology": topology,
        "nodes": nodes,
        "controller": nodes[0]["name"],
    })
    return cfg


def setup_wizard():
    cfg = load_config()
    legacy_values = {}

    if LEGACY_CONFIG.exists() and yes_no(
        "Existing v1/v2 DGX manager configuration found. Import its known settings?", True
    ):
        cfg, legacy_values = import_legacy_config(cfg)

    print(f"\nDGX Spark Command Center {__version__} - Appliance Setup")
    print("This setup does not stop any running model or container.")
    print("For multi-Spark systems, guided pairing is strongly recommended.\n")

    default_name = cfg["cluster"].get("name", "DGX Spark Cluster")
    cluster_name = input(f"Cluster name [{default_name}]: ").strip() or default_name

    while True:
        default_count = cfg["cluster"].get("spark_count", 1)
        raw = input(f"How many DGX Sparks are in this cluster? [{default_count}]: ").strip()
        if not raw:
            count = int(default_count)
            break
        try:
            count = int(raw)
            if count >= 1:
                break
        except ValueError:
            pass
        print("Enter a whole number of 1 or more.")

    topology = _choose_topology(count)

    if count > 1:
        method = choose(
            "\nHow should the nodes be configured?",
            [
                ("1", "Guided two-sided pairing (recommended)"),
                ("2", "Enter every hostname/IP/interface manually"),
            ],
            "1",
        )
        if method == "1":
            print("\nGUIDED PAIRING")
            print(f"The same {__version__} package only needs to be extracted on each worker.")
            print("You do not need to guess Spark 2's LAN IP, ConnectX IP, or interface name.")
            print("This controller will print a code and tell you exactly what to paste on the worker.")
            print()
            print("On each worker, make sure the package is extracted:")
            print("  cd ~")
            print(f"  unzip -o dgx-spark-command-center-v{__version__}.zip")
            print(f"  cd ~/dgx-spark-command-center-v{__version__}")
            print()
            print("Then prepare this command but do not run it until instructed:")
            print("  ./pair-node.sh worker")
            print()
            input("Press Enter to start controller pairing: ")
            controller_flow(count - 1, topology)
            cfg = load_config()
            cfg["cluster"]["name"] = cluster_name
        else:
            cfg["cluster"]["name"] = cluster_name
            cfg = _manual_nodes(cfg, count, topology, legacy_values)
    else:
        # For a single Spark, auto-detect the normal LAN interface and allow the
        # user to confirm any ConnectX interface without requiring peer data.
        info = detect_local("controller", interactive=True)
        user = info["username"]
        cfg["cluster"].update({
            "name": cluster_name,
            "spark_count": 1,
            "topology": "single",
            "controller": info["hostname"],
            "ssh_user": user,
            "nodes": [{
                "name": info["hostname"],
                "management_ip": info.get("management_ip", ""),
                "cluster_ip": info.get("cluster_ip", ""),
                "connectx_interface": info.get("cluster_iface", ""),
                "management_interface": info.get("management_iface", ""),
                "role": "controller",
                "ssh_user": user,
                "local": True,
            }],
        })

    access = choose(
        "\nWeb command center access",
        [
            ("1", "Localhost only, use SSH/NVIDIA Sync tunnel (recommended)"),
            ("2", "HTTPS on trusted LAN (certificate required)"),
        ],
        "1",
    )
    cfg["web"]["host"] = "127.0.0.1"
    cfg["web"]["require_auth"] = True
    if access == "2":
        cert = input("TLS certificate path: ").strip()
        key = input("TLS private key path: ").strip()
        if cert and key and Path(cert).expanduser().is_file() and Path(key).expanduser().is_file():
            cfg["web"].update({"host": "0.0.0.0", "tls_cert": cert, "tls_key": key})
        else:
            print("Certificate files were not found. Dashboard remains localhost-only; use NVIDIA Sync or an SSH tunnel.")

    cfg["gateway"]["enabled"] = yes_no("Enable the unified OpenAI-compatible API gateway on port 8788?", True)
    if cfg["gateway"]["enabled"] and access == "2" and cfg["web"].get("tls_cert") and cfg["web"].get("tls_key"):
        cfg["gateway"].update({
            "host": "0.0.0.0",
            "tls_cert": cfg["web"]["tls_cert"],
            "tls_key": cfg["web"]["tls_key"],
        })
    else:
        cfg["gateway"]["host"] = "127.0.0.1"

    cfg["monitoring"]["enabled"] = yes_no(
        "Install centralized monitoring (DCGM + Node Exporter + Prometheus + Grafana)?",
        False,
    )

    save_config(cfg)
    secrets = load_secrets()
    # V4 has no runtime dependence on the old installer config. Import its
    # API/Hugging Face credentials once into the new private secrets store.
    if legacy_values.get("VLLM_API_KEY") and not secrets.get("vllm_api_key"):
        secrets["vllm_api_key"] = legacy_values["VLLM_API_KEY"]
    if legacy_values.get("HF_TOKEN") and not secrets.get("hf_token"):
        secrets["hf_token"] = legacy_values["HF_TOKEN"]
    save_secrets(secrets)

    user = cfg["cluster"].get("ssh_user", os.environ.get("USER", ""))
    configured = [Node.from_dict(d, user) for d in cfg["cluster"].get("nodes", [])]

    print("\nConnectivity check:")
    for n in configured:
        if n.local:
            print(f"  {n.name}: LOCAL")
        else:
            print(f"  {n.name}: {'SSH READY' if Executor(n).reachable() else 'SSH NOT READY'}")

    print("\nSetup saved. Nothing currently running was stopped.")

    if configured and yes_no(
        "Scan all configured Sparks for v1/v2 resources and import them into V4?", True
    ):
        scan = scan_cluster(configured)
        assets = flattened(scan)
        print(f"Legacy scan found {len(assets)} resource(s).")
        counts = {}
        for asset in assets:
            counts[asset["kind"]] = counts.get(asset["kind"], 0) + 1
        for kind, qty in sorted(counts.items()):
            print(f"  {kind}: {qty}")
        if assets and yes_no(
            "Adopt these resources into the V4 registry so they can be managed/removed here?",
            True,
        ):
            result = adopt(scan, Registry())
            print(
                f"Adopted {result['assets']} resource(s) and mapped "
                f"{len(result['workloads'])} workload(s)."
            )
            print("Shared model caches and Docker images are retained until explicitly removed.")

    return cfg
