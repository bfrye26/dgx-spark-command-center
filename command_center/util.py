from __future__ import annotations
import json
import os
import shlex
import subprocess
import secrets
from pathlib import Path
from typing import Any

def run(cmd, *, check=False, capture=True, timeout=None, shell=False, env=None, input_text=None):
    if isinstance(cmd, str) and not shell:
        cmd = shlex.split(cmd)
    return subprocess.run(
        cmd, check=check, text=True, capture_output=capture,
        timeout=timeout, shell=shell, env=env, input=input_text
    )

def atomic_json(path: Path, data: Any, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(tmp, mode)
    tmp.replace(path)

def load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default

def yes_no(prompt: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    ans = input(f"{prompt} {suffix}: ").strip().lower()
    if not ans:
        return default
    return ans in {"y", "yes"}

def choose(prompt: str, options: list[tuple[str, str]], default: str | None = None) -> str:
    print(prompt)
    for key, label in options:
        marker = " (default)" if key == default else ""
        print(f"  {key}) {label}{marker}")
    while True:
        ans = input("Choose: ").strip()
        if not ans and default is not None:
            return default
        if any(ans == key for key, _ in options):
            return ans
        print("Invalid choice.")

def secret_token(nbytes: int = 24) -> str:
    return secrets.token_hex(nbytes)

def human_bytes(n) -> str:
    if n is None:
        return "unknown"
    n = float(n)
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    for unit in units:
        if abs(n) < 1024 or unit == units[-1]:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"
