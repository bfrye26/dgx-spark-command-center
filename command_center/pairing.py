from __future__ import annotations

import base64
import getpass
import hashlib
import json
import os
import re
import socket
import subprocess
from pathlib import Path

PAIR_PREFIX = "DGXCCPAIR1."
CONFIG_DIR = Path.home() / ".config" / "dgx-spark-command-center"
CONFIG_FILE = CONFIG_DIR / "config.json"
PAIR_DIR = CONFIG_DIR / "pairing"
SSH_DIR = Path.home() / ".ssh"
PAIR_KEY = SSH_DIR / "dgxcc_ed25519"
AUTH_KEYS = SSH_DIR / "authorized_keys"
SSH_CONFIG = SSH_DIR / "config"


def run(cmd, timeout=20):
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)


def ensure_dirs():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    SSH_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(SSH_DIR, 0o700)


def default_route():
    p = run(["ip", "-j", "route", "show", "default"])
    try:
        routes = json.loads(p.stdout or "[]")
    except Exception:
        routes = []
    for route in routes:
        dev = route.get("dev")
        if dev:
            return dev
    return ""


def interfaces():
    p = run(["ip", "-j", "-4", "addr", "show"])
    try:
        raw = json.loads(p.stdout or "[]")
    except Exception:
        raw = []

    default_dev = default_route()
    out = []
    for item in raw:
        name = item.get("ifname", "")
        if not name or name == "lo":
            continue

        addrs = []
        for ai in item.get("addr_info", []):
            if ai.get("family") != "inet":
                continue
            local = ai.get("local")
            if local:
                addrs.append({
                    "ip": local,
                    "prefixlen": ai.get("prefixlen"),
                    "scope": ai.get("scope"),
                })

        driver = ""
        vendor = ""
        try:
            dp = Path("/sys/class/net") / name / "device" / "driver"
            if dp.exists():
                driver = dp.resolve().name
        except Exception:
            pass
        try:
            vp = Path("/sys/class/net") / name / "device" / "vendor"
            if vp.exists():
                vendor = vp.read_text().strip()
        except Exception:
            pass

        kind = "other"
        if driver == "mlx5_core" or vendor.lower() == "0x15b3":
            kind = "connectx"
        elif name == default_dev:
            kind = "management"

        out.append({
            "name": name,
            "state": item.get("operstate"),
            "mtu": item.get("mtu"),
            "mac": item.get("address"),
            "driver": driver,
            "vendor": vendor,
            "kind": kind,
            "default_route": name == default_dev,
            "addresses": addrs,
        })
    return out


def _choose_from(candidates, title, recommended_index=0):
    if not candidates:
        return None
    if len(candidates) == 1:
        c = candidates[0]
        ips = ", ".join(f"{a['ip']}/{a.get('prefixlen','')}" for a in c.get("addresses", [])) or "no IPv4 address"
        print(f"{title}: {c['name']} ({ips})")
        return c

    print(f"\n{title}")
    for i, c in enumerate(candidates, 1):
        ips = ", ".join(
            f"{a['ip']}/{a.get('prefixlen','')}" for a in c.get("addresses", [])
        ) or "no IPv4 address"
        hint = "  [recommended]" if i - 1 == recommended_index else ""
        print(
            f"  {i}) {c['name']:<16} {ips:<28} "
            f"driver={c.get('driver') or '?'} state={c.get('state')}{hint}"
        )
    while True:
        raw = input(f"Choose 1-{len(candidates)} [{recommended_index+1}]: ").strip()
        if not raw:
            return candidates[recommended_index]
        if raw.isdigit() and 1 <= int(raw) <= len(candidates):
            return candidates[int(raw)-1]
        print("Invalid choice.")


def _pick_ip(iface, purpose):
    addrs = iface.get("addresses", [])
    if not addrs:
        return ""
    if len(addrs) == 1:
        return addrs[0]["ip"]
    print(f"\n{purpose} IPs on {iface['name']}:")
    for i, a in enumerate(addrs, 1):
        print(f"  {i}) {a['ip']}/{a.get('prefixlen')}")
    while True:
        raw = input(f"Choose 1-{len(addrs)} [1]: ").strip()
        if not raw:
            return addrs[0]["ip"]
        if raw.isdigit() and 1 <= int(raw) <= len(addrs):
            return addrs[int(raw)-1]["ip"]


def _static_connectx(iface_name, role):
    suggested = "10.77.0.1/24" if role == "controller" else "10.77.0.2/24"
    print(f"\nThe selected ConnectX interface {iface_name} has no IPv4 address.")
    print("For a direct two-Spark link, Command Center can create a dedicated NetworkManager profile.")
    print(f"Suggested address for this {role}: {suggested}")
    ans = input("Configure that address now? [y/N]: ").strip().lower()
    if ans not in {"y", "yes"}:
        return ""
    if run(["bash", "-lc", "command -v nmcli"]).returncode != 0:
        print("nmcli is not available. Configure the ConnectX address manually, then rerun pairing.")
        return ""
    profile = f"dgxcc-connectx-{iface_name}"
    exists = run(["nmcli", "-t", "-f", "NAME", "connection", "show"])
    if profile in exists.stdout.splitlines():
        print(f"NetworkManager profile {profile} already exists; bringing it up.")
        up = run(["sudo", "nmcli", "connection", "up", profile], timeout=60)
        if up.returncode != 0:
            print(up.stderr.strip())
            return ""
        return suggested.split("/", 1)[0]
    cmd = [
        "sudo", "nmcli", "connection", "add",
        "type", "ethernet",
        "ifname", iface_name,
        "con-name", profile,
        "ipv4.method", "manual",
        "ipv4.addresses", suggested,
        "ipv4.never-default", "yes",
        "ipv6.method", "disabled",
        "connection.autoconnect", "yes",
    ]
    p = run(cmd, timeout=60)
    if p.returncode != 0:
        print("Could not create NetworkManager profile:")
        print(p.stderr.strip())
        return ""
    up = run(["sudo", "nmcli", "connection", "up", profile], timeout=60)
    if up.returncode != 0:
        print("Profile created, but bringing it up failed:")
        print(up.stderr.strip())
        return ""
    return suggested.split("/", 1)[0]


def detect_local(role, interactive=True):
    ifaces = interfaces()
    mgmt_candidates = [x for x in ifaces if x["default_route"] and x["addresses"]]
    if not mgmt_candidates:
        mgmt_candidates = [x for x in ifaces if x["addresses"] and x["kind"] != "connectx"]

    cx_all = [x for x in ifaces if x["kind"] == "connectx"]
    cx_candidates = [x for x in cx_all if not x["default_route"]] or cx_all

    mgmt = _choose_from(mgmt_candidates, "Normal LAN/management interface") if interactive else (mgmt_candidates[0] if mgmt_candidates else None)
    cx = _choose_from(cx_candidates, "ConnectX interface") if interactive else (cx_candidates[0] if cx_candidates else None)

    mgmt_ip = _pick_ip(mgmt, "Management") if mgmt else ""
    cluster_ip = _pick_ip(cx, "ConnectX") if cx else ""

    if cx and not cluster_ip and interactive:
        cluster_ip = _static_connectx(cx["name"], role)

    return {
        "hostname": socket.gethostname(),
        "username": getpass.getuser(),
        "role": role,
        "management_iface": mgmt["name"] if mgmt else "",
        "management_ip": mgmt_ip,
        "cluster_iface": cx["name"] if cx else "",
        "cluster_ip": cluster_ip,
        "interfaces": ifaces,
    }


def ensure_pair_key():
    ensure_dirs()
    if not PAIR_KEY.exists():
        p = run([
            "ssh-keygen", "-t", "ed25519",
            "-f", str(PAIR_KEY),
            "-N", "",
            "-C", f"dgxcc@{socket.gethostname()}",
        ], timeout=30)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.strip())
    pub = PAIR_KEY.with_suffix(".pub").read_text(encoding="utf-8").strip()
    return pub


def fingerprint(pubkey):
    return hashlib.sha256(pubkey.encode("utf-8")).hexdigest()[:16]


def encode_card(card):
    raw = json.dumps(card, separators=(",", ":"), sort_keys=True).encode("utf-8")
    token = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return PAIR_PREFIX + token


def decode_card(token):
    token = token.strip()
    if token.startswith("-----BEGIN"):
        lines = [
            x.strip() for x in token.splitlines()
            if x.strip() and not x.startswith("-----")
        ]
        token = "".join(lines)
    if not token.startswith(PAIR_PREFIX):
        raise ValueError("This is not a DGX Spark Command Center pairing code.")
    data = token[len(PAIR_PREFIX):]
    data += "=" * ((4 - len(data) % 4) % 4)
    return json.loads(base64.urlsafe_b64decode(data.encode("ascii")).decode("utf-8"))


def card_for(role):
    info = detect_local(role, interactive=True)
    pub = ensure_pair_key()
    info.update({
        "version": 1,
        "type": "dgxcc-pair",
        "ssh_public_key": pub,
        "ssh_key_fingerprint": fingerprint(pub),
    })
    return info


def authorize_peer(card):
    ensure_dirs()
    pub = card.get("ssh_public_key", "").strip()
    if not pub:
        raise ValueError("Pairing card does not contain an SSH public key.")
    existing = AUTH_KEYS.read_text(encoding="utf-8", errors="ignore") if AUTH_KEYS.exists() else ""
    if pub not in existing:
        with AUTH_KEYS.open("a", encoding="utf-8") as f:
            if existing and not existing.endswith("\n"):
                f.write("\n")
            f.write(pub + "\n")
    os.chmod(AUTH_KEYS, 0o600)


def update_ssh_config(card):
    ensure_dirs()
    hosts = [card.get("management_ip", ""), card.get("cluster_ip", ""), card.get("hostname", "")]
    hosts = [h for h in hosts if h]
    if not hosts:
        return
    block_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", card.get("hostname") or card.get("management_ip") or "peer")
    begin = f"# BEGIN DGXCC {block_id}"
    end = f"# END DGXCC {block_id}"
    old = SSH_CONFIG.read_text(encoding="utf-8", errors="ignore") if SSH_CONFIG.exists() else ""
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end) + r"\n?", re.S)
    old = pattern.sub("", old)
    block = (
        f"{begin}\n"
        f"Host {' '.join(hosts)}\n"
        f"    User {card.get('username') or getpass.getuser()}\n"
        f"    IdentityFile {PAIR_KEY}\n"
        f"    IdentitiesOnly yes\n"
        f"    StrictHostKeyChecking accept-new\n"
        f"{end}\n"
    )
    SSH_CONFIG.write_text(old.rstrip() + "\n\n" + block, encoding="utf-8")
    os.chmod(SSH_CONFIG, 0o600)


def _load_cfg():
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {
            "schema": 1,
            "cluster": {
                "name": "DGX Spark Cluster",
                "spark_count": 1,
                "topology": "single",
                "controller": "",
                "ssh_user": getpass.getuser(),
                "ssh_identity": str(PAIR_KEY),
                "nodes": [],
            },
            "web": {"host": "127.0.0.1", "port": 8787, "require_auth": True},
            "monitoring": {
                "enabled": False,
                "prometheus_port": 9090,
                "grafana_port": 3000,
                "dcgm_port": 9400,
                "node_exporter_port": 9100,
            },
            "preferences": {
                "default_interface": "api",
                "allow_experimental": False,
                "keep_models_on_uninstall": True,
            },
            "legacy": {"imported": False},
        }


def save_cluster(local_card, peer_cards, topology="direct-2"):
    ensure_dirs()
    cfg = _load_cfg()
    all_cards = [local_card] + peer_cards
    controller = next((x for x in all_cards if x.get("role") == "controller"), local_card)
    nodes = []
    for c in all_cards:
        nodes.append({
            "name": c["hostname"],
            "management_ip": c.get("management_ip", ""),
            "cluster_ip": c.get("cluster_ip", ""),
            "connectx_interface": c.get("cluster_iface", ""),
            "management_interface": c.get("management_iface", ""),
            "role": "controller" if c.get("role") == "controller" else "worker",
            "ssh_user": c.get("username", ""),
            "local": c["hostname"] == local_card["hostname"],
        })

    cfg.setdefault("cluster", {})
    cfg["cluster"].update({
        "spark_count": len(nodes),
        "topology": topology if len(nodes) > 1 else "single",
        "controller": controller["hostname"],
        "ssh_user": local_card.get("username", getpass.getuser()),
        "ssh_identity": str(PAIR_KEY),
        "nodes": nodes,
    })
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.chmod(CONFIG_FILE, 0o600)

    for c in peer_cards:
        out = PAIR_DIR / f"{c['hostname']}.json"
        out.write_text(json.dumps(c, indent=2), encoding="utf-8")
        os.chmod(out, 0o600)


def ping(ip):
    if not ip:
        return False
    return run(["ping", "-c", "2", "-W", "2", ip], timeout=8).returncode == 0


def ssh_test(card):
    host = card.get("management_ip")
    if not host:
        return False, "No management IP"
    user = card.get("username") or getpass.getuser()
    p = run([
        "ssh", "-i", str(PAIR_KEY),
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
        "-o", "StrictHostKeyChecking=accept-new",
        f"{user}@{host}",
        "printf DGXCC_OK",
    ], timeout=10)
    return p.returncode == 0 and "DGXCC_OK" in p.stdout, (p.stderr or p.stdout).strip()


def summary(local, peer):
    print("\n" + "=" * 72)
    print("PAIRING SUMMARY")
    print("=" * 72)
    print(f"Local:  {local['hostname']}")
    print(f"  LAN:      {local.get('management_iface') or '?':<16} {local.get('management_ip') or 'MISSING'}")
    print(f"  ConnectX: {local.get('cluster_iface') or '?':<16} {local.get('cluster_ip') or 'MISSING'}")
    print(f"Peer:   {peer['hostname']}")
    print(f"  LAN:      {peer.get('management_iface') or '?':<16} {peer.get('management_ip') or 'MISSING'}")
    print(f"  ConnectX: {peer.get('cluster_iface') or '?':<16} {peer.get('cluster_ip') or 'MISSING'}")
    print("=" * 72)


def controller_flow(worker_count=1, topology=None):
    ensure_dirs()
    print("\nDGX Spark guided pairing: CONTROLLER")
    print("This terminal will tell you exactly what to do on each worker.\n")
    local = card_for("controller")
    if topology is None:
        topology = "direct-2" if worker_count == 1 else "switch"
    local["topology"] = topology
    code = encode_card(local)

    print("\nSTEP 1 OF 3 - CONTROLLER CARD")
    print("Copy the entire one-line code below:")
    print()
    print(code)
    print()
    print("Now go to Spark 2.")
    print("From the extracted V4 package folder run:")
    print("  ./pair-node.sh worker")
    print("When Spark 2 asks for the CONTROLLER pairing code, paste the line above.")
    print("Spark 2 will return a WORKER response code.")
    print("Come back to this terminal and paste that response below.")

    peers = []
    for index in range(worker_count):
        print(f"\nSTEP 2 OF 3 - IMPORT WORKER {index+1}/{worker_count}")
        while True:
            raw = input("Paste WORKER response code: ").strip()
            try:
                peer = decode_card(raw)
                if peer.get("role") != "worker":
                    raise ValueError("The pasted card is not a worker response.")
                break
            except Exception as e:
                print("Could not read that code:", e)

        authorize_peer(peer)
        update_ssh_config(peer)
        peers.append(peer)
        save_cluster(local, peers, topology=topology)

        summary(local, peer)

        print("\nTesting the normal LAN path...")
        lan_ok = ping(peer.get("management_ip", ""))
        print("  LAN ping:", "PASS" if lan_ok else "FAIL")

        print("Testing passwordless SSH...")
        ssh_ok, ssh_msg = ssh_test(peer)
        print("  SSH:", "PASS" if ssh_ok else "FAIL")
        if not ssh_ok and ssh_msg:
            print("      ", ssh_msg[-300:])

        print("Testing the ConnectX path...")
        cx_ok = ping(peer.get("cluster_ip", ""))
        print("  ConnectX ping:", "PASS" if cx_ok else "FAIL")

        if not cx_ok:
            print()
            print("ConnectX did not respond. Do not guess addresses.")
            print("On the worker, rerun:")
            print("  ./pair-node.sh inspect")
            print("and verify the interface/IP it reports.")

    print("\nSTEP 3 OF 3 - PAIRING COMPLETE")
    print("Cluster configuration was written to:")
    print(f"  {CONFIG_FILE}")
    print()
    print("On Spark 1, verify with:")
    print("  dgx-spark status")
    print("  dgx-spark pair verify")
    print()
    print("On each worker, the controller details were also saved locally.")
    print()
    answer = input("Bootstrap/install the full Command Center worker runtime on all paired Sparks now? [Y/n]: ").strip().lower()
    if answer != "n":
        try:
            from .workers import bootstrap_all
            results = bootstrap_all(force=False, verbose=True)
            if any(err for _, _, err in results):
                print("One or more workers need attention. You can retry later with: dgx-spark nodes bootstrap")
            else:
                print("All paired workers are now controller-managed.")
        except Exception as exc:
            print("Worker bootstrap could not complete:", exc)
            print("Retry later from the controller with: dgx-spark nodes bootstrap")


def worker_flow():
    ensure_dirs()
    print("\nDGX Spark guided pairing: WORKER")
    print()
    print("Your controller terminal should be showing a long code beginning with:")
    print(f"  {PAIR_PREFIX}")
    print()
    while True:
        raw = input("Paste the CONTROLLER pairing code here: ").strip()
        try:
            controller = decode_card(raw)
            if controller.get("role") != "controller":
                raise ValueError("The pasted card is not a controller card.")
            break
        except Exception as e:
            print("Could not read that code:", e)

    local = card_for("worker")
    authorize_peer(controller)
    update_ssh_config(controller)
    save_cluster(local, [controller], topology=controller.get("topology", "direct-2"))

    summary(local, controller)

    print("\nTesting controller LAN reachability...")
    print("  LAN ping:", "PASS" if ping(controller.get("management_ip", "")) else "FAIL")
    print("Testing controller ConnectX reachability...")
    print("  ConnectX ping:", "PASS" if ping(controller.get("cluster_ip", "")) else "FAIL")

    response = encode_card(local)
    print("\nWORKER RESPONSE CODE")
    print("Copy the entire one-line code below and return to Spark 1:")
    print()
    print(response)
    print()
    print("Spark 1 is waiting for this exact response.")
    print()
    print("This worker has already authorized Spark 1's dedicated Command Center SSH key.")
    print("After Spark 1 accepts the response it will test passwordless SSH automatically.")


def inspect_flow():
    print("\nDGX Spark network inspection")
    print("=" * 72)
    print(f"Hostname: {socket.gethostname()}")
    print(f"User:     {getpass.getuser()}")
    print()
    for iface in interfaces():
        ips = ", ".join(
            f"{a['ip']}/{a.get('prefixlen')}" for a in iface.get("addresses", [])
        ) or "(no IPv4)"
        print(
            f"{iface['name']:<18} "
            f"kind={iface['kind']:<10} "
            f"driver={iface.get('driver') or '?':<12} "
            f"state={iface.get('state') or '?':<8} "
            f"{ips}"
        )


def verify_flow():
    cfg = _load_cfg()
    nds = cfg.get("cluster", {}).get("nodes", [])
    if not nds:
        print("No paired cluster configuration found.")
        return
    local_name = socket.gethostname()
    print(f"\nVerifying cluster from {local_name}")
    print("=" * 72)
    for node in nds:
        if node.get("name") == local_name or node.get("local"):
            continue
        card = {
            "hostname": node.get("name"),
            "username": node.get("ssh_user") or cfg.get("cluster", {}).get("ssh_user"),
            "management_ip": node.get("management_ip"),
            "cluster_ip": node.get("cluster_ip"),
            "management_iface": node.get("management_interface", ""),
            "cluster_iface": node.get("connectx_interface", ""),
        }
        print(f"\n{card['hostname']}")
        print("  LAN ping:      ", "PASS" if ping(card.get("management_ip", "")) else "FAIL")
        print("  ConnectX ping: ", "PASS" if ping(card.get("cluster_ip", "")) else "FAIL")
        ok, msg = ssh_test(card)
        print("  SSH:           ", "PASS" if ok else "FAIL")
        if not ok and msg:
            print("                  ", msg[-300:])


def main():
    import argparse
    ap = argparse.ArgumentParser(description="DGX Spark Command Center guided node pairing")
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("controller")
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--topology", choices=["direct-2", "switch", "ring", "other"])
    sub.add_parser("worker")
    sub.add_parser("inspect")
    sub.add_parser("verify")
    args = ap.parse_args()

    if args.mode == "controller":
        controller_flow(max(1, args.workers), args.topology)
    elif args.mode == "worker":
        worker_flow()
    elif args.mode == "inspect":
        inspect_flow()
    elif args.mode == "verify":
        verify_flow()


if __name__ == "__main__":
    main()
