from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import DATA_DIR

DB = DATA_DIR / "workbench.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conn():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=30, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute(
        """CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        owner TEXT NOT NULL,
        title TEXT NOT NULL,
        model TEXT,
        connection TEXT,
        instance TEXT,
        endpoint TEXT,
        system_prompt TEXT,
        settings TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        metadata TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        )"""
    )
    c.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id,id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_conversations_owner_updated ON conversations(owner,updated_at DESC)")
    c.commit()
    return c


def _safe_json(value: Any, fallback):
    try:
        return json.loads(value) if isinstance(value, str) else value
    except Exception:
        return fallback


def create_conversation(
    owner: str,
    *,
    title: str = "New chat",
    model: str = "",
    connection: str = "gateway",
    instance: str = "",
    endpoint: str = "",
    system_prompt: str = "",
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ident = "chat-" + uuid.uuid4().hex[:16]
    now = _now()
    with closing(_conn()) as c:
        c.execute(
            """INSERT INTO conversations
            (id,owner,title,model,connection,instance,endpoint,system_prompt,settings,created_at,updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                ident,
                owner,
                str(title or "New chat")[:160],
                model,
                connection,
                instance,
                endpoint,
                system_prompt,
                json.dumps(settings or {}),
                now,
                now,
            ),
        )
        c.commit()
    return get_conversation(ident)


def update_conversation(conversation_id: str, **fields):
    allowed = {"title", "model", "connection", "instance", "endpoint", "system_prompt", "settings"}
    cleaned = {k: v for k, v in fields.items() if k in allowed}
    if "settings" in cleaned and not isinstance(cleaned["settings"], str):
        cleaned["settings"] = json.dumps(cleaned["settings"] or {})
    if not cleaned:
        return get_conversation(conversation_id)
    cleaned["updated_at"] = _now()
    keys = list(cleaned)
    with closing(_conn()) as c:
        c.execute(
            "UPDATE conversations SET " + ",".join(f"{k}=?" for k in keys) + " WHERE id=?",
            [cleaned[k] for k in keys] + [conversation_id],
        )
        c.commit()
    return get_conversation(conversation_id)


def append_message(conversation_id: str, role: str, content: str, metadata: dict[str, Any] | None = None):
    now = _now()
    with closing(_conn()) as c:
        c.execute(
            "INSERT INTO messages(conversation_id,role,content,metadata,created_at) VALUES (?,?,?,?,?)",
            (conversation_id, role, content, json.dumps(metadata or {}), now),
        )
        c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, conversation_id))
        c.commit()


def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    with closing(_conn()) as c:
        row = c.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if not row:
            return None
        messages = c.execute(
            "SELECT id,role,content,metadata,created_at FROM messages WHERE conversation_id=? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    item = dict(row)
    item["settings"] = _safe_json(item.get("settings"), {}) or {}
    item["messages"] = []
    for msg in messages:
        m = dict(msg)
        m["metadata"] = _safe_json(m.get("metadata"), {}) or {}
        item["messages"].append(m)
    return item


def list_conversations(owner: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    query = "SELECT * FROM conversations"
    args: list[Any] = []
    if owner is not None:
        query += " WHERE owner=?"
        args.append(owner)
    query += " ORDER BY updated_at DESC LIMIT ?"
    args.append(max(1, min(int(limit), 500)))
    with closing(_conn()) as c:
        rows = c.execute(query, args).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["settings"] = _safe_json(item.get("settings"), {}) or {}
        out.append(item)
    return out


def delete_conversation(conversation_id: str):
    with closing(_conn()) as c:
        c.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
        changed = c.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)).rowcount
        c.commit()
    return bool(changed)
