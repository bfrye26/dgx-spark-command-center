from __future__ import annotations

import hashlib
import json
import smtplib
import sqlite3
import ssl
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any
from urllib.parse import urlparse

import requests

from .config import load_secrets, save_secrets
from .paths import EVENTS_DB, ensure_dirs

_THREAD: threading.Thread | None = None
_STOP = threading.Event()
_LOCK = threading.RLock()
_SEVERITY = {"info": 10, "warning": 20, "error": 30, "critical": 40}
_CHANNEL_TYPES = {"webhook", "slack", "discord", "email"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conn():
    ensure_dirs()
    c = sqlite3.connect(EVENTS_DB, timeout=30, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute(
        """CREATE TABLE IF NOT EXISTS events (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        severity TEXT NOT NULL,
        title TEXT NOT NULL,
        message TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'command-center',
        details TEXT NOT NULL DEFAULT '{}',
        acknowledged INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS event_deliveries (
        id TEXT PRIMARY KEY,
        event_id TEXT NOT NULL,
        channel_id TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        attempt INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        next_attempt_at REAL NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(event_id) REFERENCES events(id) ON DELETE CASCADE
        )"""
    )
    c.execute("CREATE INDEX IF NOT EXISTS idx_event_deliveries_pending ON event_deliveries(status,next_attempt_at)")
    c.commit()
    return c


def _decode_event(row) -> dict[str, Any] | None:
    if not row:
        return None
    data = dict(row)
    try:
        data["details"] = json.loads(data.get("details") or "{}")
    except Exception:
        data["details"] = {}
    data["acknowledged"] = bool(data.get("acknowledged"))
    return data


def _channel_store() -> list[dict[str, Any]]:
    sec = load_secrets()
    rows = sec.get("notification_channels") or []
    return [dict(x) for x in rows if isinstance(x, dict)]


def _save_channels(rows: list[dict[str, Any]]) -> None:
    sec = load_secrets()
    sec["notification_channels"] = rows
    save_secrets(sec)


def _target_summary(channel: dict[str, Any]) -> str:
    kind = str(channel.get("type") or "")
    if kind == "email":
        recipients = channel.get("to") or []
        if isinstance(recipients, str):
            recipients = [recipients]
        return ", ".join(str(x) for x in recipients[:3]) or "SMTP email"
    raw = str(channel.get("url") or "")
    try:
        parsed = urlparse(raw)
        if parsed.scheme and parsed.netloc:
            tail = parsed.path.rstrip("/").split("/")[-1]
            if tail:
                tail = tail[:4] + "…" + tail[-3:] if len(tail) > 9 else "…"
            return f"{parsed.scheme}://{parsed.netloc}/{tail}" if tail else f"{parsed.scheme}://{parsed.netloc}"
    except Exception:
        pass
    return "Configured"


def _public_channel(channel: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(channel.get("id") or ""),
        "name": str(channel.get("name") or channel.get("type") or "Notification"),
        "type": str(channel.get("type") or ""),
        "enabled": bool(channel.get("enabled", True)),
        "min_severity": str(channel.get("min_severity") or "info"),
        "events": list(channel.get("events") or ["*"]),
        "target": _target_summary(channel),
        "configured": bool(channel.get("url") or channel.get("smtp_host")),
        "created_at": channel.get("created_at"),
        "updated_at": channel.get("updated_at"),
    }


def list_channels() -> list[dict[str, Any]]:
    return [_public_channel(x) for x in _channel_store()]


def _validate_url(value: str) -> str:
    value = str(value or "").strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Webhook URL must use http:// or https://")
    return value


def save_channel(data: dict[str, Any], channel_id: str = "") -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("channel must be an object")
    kind = str(data.get("type") or "").strip().lower()
    if kind not in _CHANNEL_TYPES:
        raise ValueError("type must be webhook, slack, discord, or email")
    rows = _channel_store()
    existing = next((x for x in rows if str(x.get("id")) == channel_id), None) if channel_id else None
    ident = channel_id or "chn-" + uuid.uuid4().hex[:12]
    base = dict(existing or {})
    base.update({
        "id": ident,
        "name": str(data.get("name") or base.get("name") or kind.title()).strip()[:80],
        "type": kind,
        "enabled": bool(data.get("enabled", base.get("enabled", True))),
        "min_severity": str(data.get("min_severity") or base.get("min_severity") or "info").lower(),
        "events": [str(x).strip() for x in (data.get("events") or base.get("events") or ["*"]) if str(x).strip()][:100],
        "updated_at": _now(),
    })
    if base["min_severity"] not in _SEVERITY:
        raise ValueError("min_severity must be info, warning, error, or critical")
    if not base["events"]:
        base["events"] = ["*"]
    if not base.get("created_at"):
        base["created_at"] = _now()

    if kind in {"webhook", "slack", "discord"}:
        if data.get("url"):
            base["url"] = _validate_url(str(data["url"]))
        elif not base.get("url"):
            raise ValueError("Webhook URL is required")
        if kind == "webhook":
            headers = data.get("headers", base.get("headers") or {})
            if not isinstance(headers, dict) or len(headers) > 32:
                raise ValueError("headers must be an object with at most 32 entries")
            base["headers"] = {str(k): str(v) for k, v in headers.items()}
    else:
        base["smtp_host"] = str(data.get("smtp_host") or base.get("smtp_host") or "").strip()
        base["smtp_port"] = int(data.get("smtp_port") or base.get("smtp_port") or 587)
        base["smtp_username"] = str(data.get("smtp_username") or base.get("smtp_username") or "").strip()
        if data.get("smtp_password"):
            base["smtp_password"] = str(data["smtp_password"])
        base["from"] = str(data.get("from") or base.get("from") or base.get("smtp_username") or "").strip()
        recipients = data.get("to", base.get("to") or [])
        if isinstance(recipients, str):
            recipients = [x.strip() for x in recipients.split(",") if x.strip()]
        base["to"] = [str(x).strip() for x in recipients if str(x).strip()][:20]
        base["use_tls"] = bool(data.get("use_tls", base.get("use_tls", True)))
        base["use_ssl"] = bool(data.get("use_ssl", base.get("use_ssl", False)))
        if not base["smtp_host"] or not base["to"] or not base["from"]:
            raise ValueError("Email notifications require smtp_host, from, and at least one recipient")
        if not (1 <= base["smtp_port"] <= 65535):
            raise ValueError("smtp_port must be between 1 and 65535")

    rows = [x for x in rows if str(x.get("id")) != ident]
    rows.append(base)
    _save_channels(rows)
    return _public_channel(base)


def delete_channel(channel_id: str) -> bool:
    rows = _channel_store()
    remaining = [x for x in rows if str(x.get("id")) != channel_id]
    if len(remaining) == len(rows):
        return False
    _save_channels(remaining)
    return True


def _matches(channel: dict[str, Any], kind: str, severity: str) -> bool:
    if not bool(channel.get("enabled", True)):
        return False
    if _SEVERITY.get(severity, 10) < _SEVERITY.get(str(channel.get("min_severity") or "info"), 10):
        return False
    wanted = {str(x) for x in (channel.get("events") or ["*"])}
    return "*" in wanted or kind in wanted


def emit(kind: str, title: str, message: str = "", *, severity: str = "info", details: dict[str, Any] | None = None, source: str = "command-center") -> dict[str, Any]:
    kind = str(kind or "event").strip()[:120]
    severity = str(severity or "info").lower()
    if severity not in _SEVERITY:
        severity = "info"
    ident = "evt-" + uuid.uuid4().hex[:16]
    created = _now()
    with _LOCK, closing(_conn()) as c:
        c.execute(
            "INSERT INTO events(id,kind,severity,title,message,source,details,acknowledged,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (ident, kind, severity, str(title or kind)[:200], str(message or "")[:4000], str(source or "command-center")[:120], json.dumps(details or {}), 0, created),
        )
        for channel in _channel_store():
            if not _matches(channel, kind, severity):
                continue
            delivery = "del-" + uuid.uuid4().hex[:16]
            c.execute(
                "INSERT INTO event_deliveries(id,event_id,channel_id,status,attempt,last_error,next_attempt_at,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (delivery, ident, str(channel.get("id") or ""), "pending", 0, None, 0, created, created),
            )
        c.commit()
        row = c.execute("SELECT * FROM events WHERE id=?", (ident,)).fetchone()
    return _decode_event(row) or {}


def list_events(limit: int = 100, *, unacknowledged_only: bool = False) -> list[dict[str, Any]]:
    limit = max(1, min(500, int(limit or 100)))
    with closing(_conn()) as c:
        where = "WHERE acknowledged=0" if unacknowledged_only else ""
        rows = c.execute(f"SELECT * FROM events {where} ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        result = []
        for row in rows:
            item = _decode_event(row) or {}
            deliveries = c.execute("SELECT status,COUNT(*) AS n FROM event_deliveries WHERE event_id=? GROUP BY status", (item["id"],)).fetchall()
            item["deliveries"] = {str(x["status"]): int(x["n"]) for x in deliveries}
            result.append(item)
    return result


def acknowledge(event_id: str, value: bool = True) -> dict[str, Any]:
    with closing(_conn()) as c:
        c.execute("UPDATE events SET acknowledged=? WHERE id=?", (1 if value else 0, event_id))
        c.commit()
        row = c.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
    if not row:
        raise KeyError(event_id)
    return _decode_event(row) or {}


def _event_for_delivery(c, delivery) -> dict[str, Any] | None:
    row = c.execute("SELECT * FROM events WHERE id=?", (delivery["event_id"],)).fetchone()
    return _decode_event(row)


def _channel_by_id(channel_id: str) -> dict[str, Any] | None:
    return next((x for x in _channel_store() if str(x.get("id")) == channel_id), None)


def _format_text(event: dict[str, Any]) -> str:
    sev = str(event.get("severity") or "info").upper()
    title = str(event.get("title") or event.get("kind") or "DGX Spark Command Center")
    message = str(event.get("message") or "")
    return f"[{sev}] {title}" + (f"\n{message}" if message else "")


def _deliver(channel: dict[str, Any], event: dict[str, Any]) -> None:
    kind = str(channel.get("type") or "")
    text = _format_text(event)
    if kind == "slack":
        response = requests.post(str(channel["url"]), json={"text": text}, timeout=10)
        response.raise_for_status()
        return
    if kind == "discord":
        response = requests.post(str(channel["url"]), json={"content": text[:1900]}, timeout=10)
        response.raise_for_status()
        return
    if kind == "webhook":
        payload = {
            "event": event,
            "command_center": {"product": "DGX Spark Command Center", "schema": 1},
        }
        headers = {str(k): str(v) for k, v in (channel.get("headers") or {}).items()}
        response = requests.post(str(channel["url"]), json=payload, headers=headers, timeout=10)
        response.raise_for_status()
        return
    if kind == "email":
        msg = EmailMessage()
        msg["Subject"] = f"DGXCC: {event.get('title') or event.get('kind')}"
        msg["From"] = str(channel.get("from") or "")
        msg["To"] = ", ".join(channel.get("to") or [])
        body = text
        if event.get("details"):
            body += "\n\nDetails:\n" + json.dumps(event["details"], indent=2, sort_keys=True)[:12000]
        msg.set_content(body)
        host = str(channel.get("smtp_host") or "")
        port = int(channel.get("smtp_port") or 587)
        username = str(channel.get("smtp_username") or "")
        password = str(channel.get("smtp_password") or "")
        if channel.get("use_ssl"):
            client = smtplib.SMTP_SSL(host, port, timeout=15, context=ssl.create_default_context())
        else:
            client = smtplib.SMTP(host, port, timeout=15)
        try:
            if channel.get("use_tls") and not channel.get("use_ssl"):
                client.starttls(context=ssl.create_default_context())
            if username:
                client.login(username, password)
            client.send_message(msg)
        finally:
            try:
                client.quit()
            except Exception:
                pass
        return
    raise RuntimeError(f"Unsupported notification channel type: {kind}")


def test_channel(channel_id: str) -> dict[str, Any]:
    channel = _channel_by_id(channel_id)
    if not channel:
        raise KeyError(channel_id)
    sample = {
        "id": "test-" + uuid.uuid4().hex[:8],
        "kind": "notification.test",
        "severity": "info",
        "title": "DGX Spark Command Center notification test",
        "message": "This channel is connected and can receive Command Center events.",
        "source": "command-center",
        "details": {"test": True},
        "created_at": _now(),
    }
    _deliver(channel, sample)
    return {"ok": True, "channel": _public_channel(channel)}


def _process_delivery(row) -> None:
    delivery = dict(row)
    with closing(_conn()) as c:
        event = _event_for_delivery(c, delivery)
    channel = _channel_by_id(str(delivery.get("channel_id") or ""))
    if not event:
        return
    if not channel or not bool(channel.get("enabled", True)):
        with closing(_conn()) as c:
            c.execute("UPDATE event_deliveries SET status='skipped',updated_at=? WHERE id=?", (_now(), delivery["id"]))
            c.commit()
        return
    attempt = int(delivery.get("attempt") or 0) + 1
    try:
        _deliver(channel, event)
        with closing(_conn()) as c:
            c.execute("UPDATE event_deliveries SET status='sent',attempt=?,last_error=NULL,updated_at=? WHERE id=?", (attempt, _now(), delivery["id"]))
            c.commit()
    except Exception as exc:
        terminal = attempt >= 5
        delay = min(3600, (2 ** max(0, attempt - 1)) * 30)
        with closing(_conn()) as c:
            c.execute(
                "UPDATE event_deliveries SET status=?,attempt=?,last_error=?,next_attempt_at=?,updated_at=? WHERE id=?",
                ("failed" if terminal else "retry", attempt, str(exc)[:2000], time.time() + delay, _now(), delivery["id"]),
            )
            c.commit()


def _loop() -> None:
    while not _STOP.is_set():
        with closing(_conn()) as c:
            row = c.execute(
                "SELECT * FROM event_deliveries WHERE status IN ('pending','retry') AND next_attempt_at<=? ORDER BY created_at ASC LIMIT 1",
                (time.time(),),
            ).fetchone()
        if row:
            _process_delivery(row)
        else:
            _STOP.wait(1)


def start() -> None:
    global _THREAD
    if _THREAD and _THREAD.is_alive():
        return
    _STOP.clear()
    _THREAD = threading.Thread(target=_loop, name="dgxcc-events", daemon=True)
    _THREAD.start()


def stop() -> None:
    _STOP.set()
