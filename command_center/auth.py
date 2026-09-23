from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .config import load_config, load_secrets
from .paths import USERS_DB

ROLE_LEVEL = {"viewer": 10, "operator": 20, "admin": 30}


@dataclass(frozen=True)
class Principal:
    username: str
    role: str
    quota: int


def _conn():
    USERS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(USERS_DB, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        role TEXT NOT NULL,
        quota INTEGER NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS sessions (
        token TEXT PRIMARY KEY,
        username TEXT NOT NULL,
        role TEXT NOT NULL,
        quota INTEGER NOT NULL,
        csrf TEXT NOT NULL,
        expires_at TEXT NOT NULL
        )"""
    )
    conn.commit()
    return conn


def _hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000).hex()


def create_user(username: str, password: str, role: str = "operator", quota: int | None = None):
    username = username.strip()
    if not username or len(username) > 64:
        raise ValueError("Username must contain 1-64 characters")
    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters")
    if role not in ROLE_LEVEL:
        raise ValueError("Role must be viewer, operator or admin")
    if quota is None:
        quota = int(load_config().get("auth", {}).get("default_job_quota", 20))
    salt = secrets.token_bytes(16)
    with closing(_conn()) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO users VALUES (?,?,?,?,?,?,?)",
            (username, _hash_password(password, salt), salt.hex(), role, max(0, int(quota)), 1, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    return {"username": username, "role": role, "quota": int(quota), "enabled": True}


def list_users():
    with closing(_conn()) as conn:
        rows = conn.execute("SELECT username,role,quota,enabled,created_at FROM users ORDER BY username").fetchall()
    return [dict(row) for row in rows]


def set_enabled(username: str, enabled: bool):
    with closing(_conn()) as conn:
        changed = conn.execute("UPDATE users SET enabled=? WHERE username=?", (int(enabled), username)).rowcount
        conn.commit()
    if not changed:
        raise KeyError(username)


def _new_session(username: str, role: str, quota: int):
    token = secrets.token_urlsafe(32)
    csrf = secrets.token_urlsafe(24)
    hours = int(load_config().get("auth", {}).get("session_hours", 12))
    expires = datetime.now(timezone.utc) + timedelta(hours=max(1, hours))
    with closing(_conn()) as conn:
        conn.execute(
            "INSERT INTO sessions VALUES (?,?,?,?,?,?)",
            (token, username, role, quota, csrf, expires.isoformat()),
        )
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (datetime.now(timezone.utc).isoformat(),))
        conn.commit()
    return {"token": token, "csrf": csrf, "expires": expires}


def login(*, username: str = "", password: str = "", bootstrap_token: str = ""):
    expected = str(load_secrets().get("dashboard_token", ""))
    if bootstrap_token and expected and hmac.compare_digest(bootstrap_token, expected):
        return _new_session("admin", "admin", 0)
    with closing(_conn()) as conn:
        row = conn.execute("SELECT * FROM users WHERE username=? AND enabled=1", (username,)).fetchone()
    if not row:
        return None
    actual = _hash_password(password, bytes.fromhex(row["salt"]))
    if not hmac.compare_digest(actual, row["password_hash"]):
        return None
    return _new_session(row["username"], row["role"], int(row["quota"]))


def logout(token: str):
    if not token:
        return
    with closing(_conn()) as conn:
        conn.execute("DELETE FROM sessions WHERE token=?", (token,))
        conn.commit()


def session(token: str) -> tuple[Principal, str] | None:
    if not token:
        return None
    with closing(_conn()) as conn:
        row = conn.execute("SELECT * FROM sessions WHERE token=?", (token,)).fetchone()
    if not row or row["expires_at"] < datetime.now(timezone.utc).isoformat():
        return None
    return Principal(row["username"], row["role"], int(row["quota"])), row["csrf"]


def permitted(principal: Principal, required: str) -> bool:
    return ROLE_LEVEL.get(principal.role, 0) >= ROLE_LEVEL.get(required, 999)
