from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from .util import run
from pathlib import Path
from .config import load_config

@dataclass
class Node:
    name: str
    management_ip: str
    cluster_ip: str = ""
    connectx_interface: str = ""
    role: str = "worker"
    ssh_user: str = ""
    local: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any], default_user: str = ""):
        return cls(
            name=d.get("name", ""),
            management_ip=d.get("management_ip", ""),
            cluster_ip=d.get("cluster_ip", ""),
            connectx_interface=d.get("connectx_interface", ""),
            role=d.get("role", "worker"),
            ssh_user=d.get("ssh_user") or default_user,
            local=bool(d.get("local", False)),
        )

class Executor:
    def __init__(self, node: Node):
        self.node = node

    def command(self, command: str, timeout: int = 30, input_text: str | None = None):
        if self.node.local:
            return run(["bash", "-lc", command], timeout=timeout, input_text=input_text)
        target = f"{self.node.ssh_user}@{self.node.management_ip}"
        cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
            "-o", "StrictHostKeyChecking=accept-new",
        ]
        pair_key = Path.home() / ".ssh" / "dgxcc_ed25519"
        if pair_key.exists():
            cmd += ["-i", str(pair_key), "-o", "IdentitiesOnly=yes"]
        cmd += [target, command]
        return run(cmd, timeout=timeout, input_text=input_text)

    def reachable(self) -> bool:
        try:
            return self.command("true", timeout=8).returncode == 0
        except Exception:
            return False


def nodes_from_config(cfg: dict[str, Any] | None = None) -> list[Node]:
    cfg = cfg or load_config()
    user = cfg["cluster"].get("ssh_user", "")
    return [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]
