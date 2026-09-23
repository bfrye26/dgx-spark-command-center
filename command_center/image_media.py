from __future__ import annotations

import json
import sqlite3
import struct
import uuid
import zlib
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import DATA_DIR

MEDIA_DIR = DATA_DIR / "workbench-media"
DB = DATA_DIR / "workbench-media.db"
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conn():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=30, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute(
        """CREATE TABLE IF NOT EXISTS media (
        id TEXT PRIMARY KEY,
        owner TEXT NOT NULL,
        original_name TEXT NOT NULL,
        stored_name TEXT NOT NULL,
        mime_type TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        created_at TEXT NOT NULL
        )"""
    )
    c.execute("CREATE INDEX IF NOT EXISTS idx_media_owner_created ON media(owner,created_at DESC)")
    c.commit()
    return c


def _detect_type(data: bytes) -> tuple[str, str]:
    if data.startswith(PNG_SIGNATURE):
        return "image/png", ".png"
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "image/jpeg", ".jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    raise ValueError("Only PNG, JPEG, and WebP images are supported")


def save_upload(owner: str, original_name: str, data: bytes) -> dict[str, Any]:
    if not data:
        raise ValueError("The uploaded image is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Image upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
    mime, ext = _detect_type(data)
    ident = "img-" + uuid.uuid4().hex[:20]
    stored = ident + ext
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    path = MEDIA_DIR / stored
    path.write_bytes(data)
    with closing(_conn()) as c:
        c.execute(
            "INSERT INTO media(id,owner,original_name,stored_name,mime_type,size_bytes,created_at) VALUES (?,?,?,?,?,?,?)",
            (ident, str(owner or "admin"), Path(str(original_name or stored)).name[:240], stored, mime, len(data), _now()),
        )
        c.commit()
    return get_media(ident) or {}


def get_media(media_id: str) -> dict[str, Any] | None:
    with closing(_conn()) as c:
        row = c.execute("SELECT * FROM media WHERE id=?", (str(media_id),)).fetchone()
    if not row:
        return None
    item = dict(row)
    item["path"] = str(MEDIA_DIR / item["stored_name"])
    item["url"] = f"/api/workbench/media/{item['id']}"
    return item


def list_media(owner: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    query = "SELECT * FROM media"
    args: list[Any] = []
    if owner is not None:
        query += " WHERE owner=?"
        args.append(owner)
    query += " ORDER BY created_at DESC LIMIT ?"
    args.append(max(1, min(int(limit), 500)))
    with closing(_conn()) as c:
        rows = c.execute(query, args).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["url"] = f"/api/workbench/media/{item['id']}"
        out.append(item)
    return out


def read_media(media_id: str) -> tuple[dict[str, Any], bytes]:
    item = get_media(media_id)
    if not item:
        raise KeyError(media_id)
    path = Path(item["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return item, path.read_bytes()


def delete_media(media_id: str) -> bool:
    item = get_media(media_id)
    if not item:
        return False
    with closing(_conn()) as c:
        changed = c.execute("DELETE FROM media WHERE id=?", (media_id,)).rowcount
        c.commit()
    try:
        Path(item["path"]).unlink(missing_ok=True)
    except Exception:
        pass
    return bool(changed)


def _iter_png_chunks(data: bytes):
    if not data.startswith(PNG_SIGNATURE):
        return
    pos = len(PNG_SIGNATURE)
    total = len(data)
    while pos + 12 <= total:
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        chunk_type = data[pos + 4:pos + 8]
        start = pos + 8
        end = start + length
        crc_end = end + 4
        if crc_end > total:
            break
        yield pos, crc_end, chunk_type, data[start:end]
        pos = crc_end
        if chunk_type == b"IEND":
            break


def extract_png_text(data: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    if not data.startswith(PNG_SIGNATURE):
        return out
    for _, _, kind, payload in _iter_png_chunks(data) or []:
        try:
            if kind == b"tEXt":
                key, value = payload.split(b"\x00", 1)
                out[key.decode("latin-1", "replace")] = value.decode("latin-1", "replace")
            elif kind == b"zTXt":
                key, rest = payload.split(b"\x00", 1)
                if len(rest) >= 2 and rest[0] == 0:
                    out[key.decode("latin-1", "replace")] = zlib.decompress(rest[1:]).decode("utf-8", "replace")
            elif kind == b"iTXt":
                # keyword\0 compression_flag compression_method language\0 translated\0 text
                key, rest = payload.split(b"\x00", 1)
                if len(rest) < 2:
                    continue
                compressed = rest[0] == 1
                rest = rest[2:]
                _, rest = rest.split(b"\x00", 1)  # language tag
                _, text = rest.split(b"\x00", 1)  # translated keyword
                if compressed:
                    text = zlib.decompress(text)
                out[key.decode("latin-1", "replace")] = text.decode("utf-8", "replace")
        except Exception:
            continue
    return out


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def inject_png_text(data: bytes, mapping: dict[str, Any]) -> bytes:
    """Insert UTF-8 iTXt chunks immediately before IEND.

    The original ComfyUI metadata is preserved. DGXCC keys are added as separate
    chunks, so PNG Info remains compatible with ComfyUI and other readers.
    """
    if not data.startswith(PNG_SIGNATURE):
        return data
    chunks = []
    for key, value in mapping.items():
        key_bytes = str(key).encode("latin-1", "replace")[:79]
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        payload = key_bytes + b"\x00\x00\x00\x00\x00" + str(text).encode("utf-8")
        chunks.append(_png_chunk(b"iTXt", payload))
    if not chunks:
        return data
    for start, _, kind, _ in _iter_png_chunks(data) or []:
        if kind == b"IEND":
            return data[:start] + b"".join(chunks) + data[start:]
    return data


def png_info(data: bytes) -> dict[str, Any]:
    mime, _ = _detect_type(data)
    result: dict[str, Any] = {"mime_type": mime, "metadata": {}, "dgxcc": None, "parameters": None}
    if mime != "image/png":
        return result
    text = extract_png_text(data)
    # Keep the response bounded. ComfyUI workflow/prompt metadata can be very large.
    bounded = {k: (v[:250_000] + "…" if len(v) > 250_000 else v) for k, v in text.items()}
    result["metadata"] = bounded
    for key in ("dgxcc", "parameters"):
        value = text.get(key)
        if not value:
            continue
        try:
            result[key] = json.loads(value)
        except Exception:
            result[key] = value
    return result
