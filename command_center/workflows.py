from __future__ import annotations

import hashlib
import hmac
import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from .config import load_config
from .events import emit as emit_event
from .job_queue import submit as submit_job, get as get_job
from .paths import WORKFLOWS_DB, ensure_dirs
from .registry import Registry
from .universal_workloads import deploy as deploy_universal, remove as remove_universal
from .util import secret_token
from .workloads import WorkloadManager

_THREAD: threading.Thread | None = None
_STOP = threading.Event()
_STEP_TOKEN_RE = re.compile(r"\{\{\s*steps\.([A-Za-z0-9_.-]+)\.([A-Za-z0-9_.-]+)\s*\}\}")
_INPUT_TOKEN_RE = re.compile(r"\{\{\s*inputs\.([A-Za-z0-9_.-]+)\s*\}\}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_column(c: sqlite3.Connection, table: str, name: str, ddl: str) -> None:
    columns = {row[1] for row in c.execute(f"PRAGMA table_info({table})").fetchall()}
    if name not in columns:
        c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def _conn():
    ensure_dirs()
    c = sqlite3.connect(WORKFLOWS_DB, timeout=30, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    c.execute(
        """CREATE TABLE IF NOT EXISTS workflows (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', definition TEXT NOT NULL,
        owner TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        )"""
    )
    _ensure_column(c, "workflows", "metadata", "TEXT NOT NULL DEFAULT '{}'")
    _ensure_column(c, "workflows", "enabled", "INTEGER NOT NULL DEFAULT 1")
    c.execute(
        """CREATE TABLE IF NOT EXISTS workflow_runs (
        id TEXT PRIMARY KEY, workflow_id TEXT NOT NULL, owner TEXT NOT NULL, status TEXT NOT NULL,
        inputs TEXT NOT NULL, context TEXT NOT NULL, error TEXT, current_step INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, FOREIGN KEY(workflow_id) REFERENCES workflows(id) ON DELETE CASCADE
        )"""
    )
    _ensure_column(c, "workflow_runs", "trigger_type", "TEXT NOT NULL DEFAULT 'manual'")
    _ensure_column(c, "workflow_runs", "trigger_id", "TEXT NOT NULL DEFAULT ''")
    c.execute(
        """CREATE TABLE IF NOT EXISTS workflow_schedules (
        id TEXT PRIMARY KEY,
        workflow_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        spec TEXT NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 1,
        owner TEXT NOT NULL DEFAULT 'admin',
        next_run_at TEXT,
        last_run_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(workflow_id) REFERENCES workflows(id) ON DELETE CASCADE
        )"""
    )
    c.execute("CREATE INDEX IF NOT EXISTS idx_workflow_schedules_due ON workflow_schedules(enabled,next_run_at)")
    c.execute(
        """CREATE TABLE IF NOT EXISTS workflow_hooks (
        id TEXT PRIMARY KEY,
        workflow_id TEXT NOT NULL,
        name TEXT NOT NULL,
        secret_hash TEXT NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 1,
        owner TEXT NOT NULL DEFAULT 'admin',
        last_run_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(workflow_id) REFERENCES workflows(id) ON DELETE CASCADE
        )"""
    )
    c.commit()
    return c


def _loads(value: Any, default: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value or "")
    except Exception:
        return default


def _decode(row):
    if not row:
        return None
    d = dict(row)
    for key in ("definition", "inputs", "context", "metadata", "spec"):
        if key in d:
            default = {"steps": []} if key == "definition" else {}
            d[key] = _loads(d[key], default)
    for key in ("enabled",):
        if key in d:
            d[key] = bool(d[key])
    return d


def _clean_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("workflow metadata must be an object")
    out: dict[str, Any] = {}
    tags = metadata.get("tags") or []
    if isinstance(tags, str):
        tags = [x.strip() for x in tags.split(",") if x.strip()]
    if tags:
        out["tags"] = [str(x).strip()[:40] for x in tags if str(x).strip()][:20]
    if metadata.get("category"):
        out["category"] = str(metadata["category"]).strip()[:80]
    if metadata.get("starter"):
        out["starter"] = True
    return out


def validate_definition(definition: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(definition, dict):
        raise ValueError("workflow definition must be an object")
    steps = definition.get("steps") or []
    if not isinstance(steps, list) or not steps:
        raise ValueError("workflow requires at least one step")
    limit = int(load_config().get("workflows", {}).get("max_steps") or 100)
    if len(steps) > max(1, min(500, limit)):
        raise ValueError(f"workflow supports at most {limit} steps")
    seen = set()
    clean = []
    for index, raw in enumerate(steps):
        if not isinstance(raw, dict):
            raise ValueError(f"step {index + 1} must be an object")
        ident = str(raw.get("id") or f"step{index + 1}").strip()
        if not re.match(r"^[A-Za-z0-9_.-]{1,64}$", ident) or ident in seen:
            raise ValueError(f"invalid or duplicate step id: {ident}")
        seen.add(ident)
        kind = str(raw.get("type") or "").strip()
        if kind not in {"job", "workload_action", "universal_deploy", "universal_remove", "delay"}:
            raise ValueError(f"unsupported workflow step type: {kind}")
        retry_raw = raw.get("retry") or {}
        if isinstance(retry_raw, int):
            retry_raw = {"max_attempts": retry_raw}
        if not isinstance(retry_raw, dict):
            raise ValueError(f"retry policy for {ident} must be an object")
        max_attempts = max(1, min(10, int(retry_raw.get("max_attempts") or 1)))
        delay_seconds = max(0.0, min(3600.0, float(retry_raw.get("delay_seconds") or 0)))
        backoff = max(1.0, min(10.0, float(retry_raw.get("backoff") or 1.0)))
        clean.append(
            {
                "id": ident,
                "type": kind,
                "name": str(raw.get("name") or ident)[:120],
                "with": raw.get("with") or {},
                "continue_on_error": bool(raw.get("continue_on_error")),
                "retry": {"max_attempts": max_attempts, "delay_seconds": delay_seconds, "backoff": backoff},
            }
        )
    return {"steps": clean}


def create(
    name: str,
    definition: dict[str, Any],
    *,
    description: str = "",
    owner: str = "admin",
    workflow_id: str = "",
    metadata: dict[str, Any] | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    definition = validate_definition(definition)
    name = str(name or "").strip()
    if not name:
        raise ValueError("workflow name is required")
    ident = workflow_id or "wf-" + uuid.uuid4().hex[:12]
    now = _now()
    with closing(_conn()) as c:
        c.execute(
            "INSERT INTO workflows(id,name,description,definition,owner,created_at,updated_at,metadata,enabled) VALUES(?,?,?,?,?,?,?,?,?)",
            (ident, name, str(description or "")[:1000], json.dumps(definition), owner, now, now, json.dumps(_clean_metadata(metadata)), int(bool(enabled))),
        )
        c.commit()
        row = c.execute("SELECT * FROM workflows WHERE id=?", (ident,)).fetchone()
    return _decode(row)


def update(
    workflow_id: str,
    name: str,
    definition: dict[str, Any],
    *,
    description: str = "",
    metadata: dict[str, Any] | None = None,
    enabled: bool | None = None,
) -> dict[str, Any]:
    definition = validate_definition(definition)
    name = str(name or "").strip()
    if not name:
        raise ValueError("workflow name is required")
    with closing(_conn()) as c:
        current = c.execute("SELECT * FROM workflows WHERE id=?", (workflow_id,)).fetchone()
        if not current:
            raise KeyError(workflow_id)
        current_d = _decode(current) or {}
        next_metadata = _clean_metadata(metadata) if metadata is not None else current_d.get("metadata") or {}
        next_enabled = bool(current_d.get("enabled", True)) if enabled is None else bool(enabled)
        c.execute(
            "UPDATE workflows SET name=?,description=?,definition=?,metadata=?,enabled=?,updated_at=? WHERE id=?",
            (name, str(description or "")[:1000], json.dumps(definition), json.dumps(next_metadata), int(next_enabled), _now(), workflow_id),
        )
        c.commit()
        row = c.execute("SELECT * FROM workflows WHERE id=?", (workflow_id,)).fetchone()
    return _decode(row)


def list_workflows() -> list[dict[str, Any]]:
    with closing(_conn()) as c:
        rows = c.execute("SELECT * FROM workflows ORDER BY updated_at DESC").fetchall()
        schedule_counts = {row["workflow_id"]: int(row["n"]) for row in c.execute("SELECT workflow_id,COUNT(*) AS n FROM workflow_schedules WHERE enabled=1 GROUP BY workflow_id").fetchall()}
        hook_counts = {row["workflow_id"]: int(row["n"]) for row in c.execute("SELECT workflow_id,COUNT(*) AS n FROM workflow_hooks WHERE enabled=1 GROUP BY workflow_id").fetchall()}
    result = []
    for row in rows:
        item = _decode(row) or {}
        item["schedule_count"] = schedule_counts.get(item.get("id"), 0)
        item["hook_count"] = hook_counts.get(item.get("id"), 0)
        result.append(item)
    return result


def delete_workflow(workflow_id: str) -> bool:
    with closing(_conn()) as c:
        active = c.execute("SELECT COUNT(*) FROM workflow_runs WHERE workflow_id=? AND status IN ('running','queued')", (workflow_id,)).fetchone()[0]
        if active:
            raise RuntimeError("Active workflow runs must finish or be cancelled before deleting the workflow")
        c.execute("DELETE FROM workflow_runs WHERE workflow_id=?", (workflow_id,))
        cur = c.execute("DELETE FROM workflows WHERE id=?", (workflow_id,))
        c.commit()
        return cur.rowcount > 0


def run(
    workflow_id: str,
    *,
    inputs: dict[str, Any] | None = None,
    owner: str = "admin",
    trigger_type: str = "manual",
    trigger_id: str = "",
) -> dict[str, Any]:
    if inputs is not None and not isinstance(inputs, dict):
        raise ValueError("workflow inputs must be an object")
    with closing(_conn()) as c:
        wf = c.execute("SELECT id,enabled,name FROM workflows WHERE id=?", (workflow_id,)).fetchone()
        if not wf:
            raise KeyError(workflow_id)
        if not bool(wf["enabled"]):
            raise RuntimeError("workflow is disabled")
        ident = "wfr-" + uuid.uuid4().hex[:14]
        now = _now()
        context = {"steps": {}, "inputs": inputs or {}}
        c.execute(
            "INSERT INTO workflow_runs(id,workflow_id,owner,status,inputs,context,error,current_step,created_at,updated_at,trigger_type,trigger_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (ident, workflow_id, owner, "queued", json.dumps(inputs or {}), json.dumps(context), None, 0, now, now, str(trigger_type or "manual")[:40], str(trigger_id or "")[:120]),
        )
        c.commit()
        row = c.execute("SELECT * FROM workflow_runs WHERE id=?", (ident,)).fetchone()
    emit_event("workflow.queued", f"Workflow queued: {wf['name']}", f"Run {ident} is queued.", details={"run_id": ident, "workflow_id": workflow_id, "trigger_type": trigger_type}, source="workflows")
    return _decode(row)


def get_run(run_id: str):
    with closing(_conn()) as c:
        row = c.execute("SELECT * FROM workflow_runs WHERE id=?", (run_id,)).fetchone()
    return _decode(row)


def list_runs(limit=100):
    with closing(_conn()) as c:
        rows = c.execute("SELECT * FROM workflow_runs ORDER BY created_at DESC LIMIT ?", (max(1, min(500, int(limit))),)).fetchall()
    return [_decode(r) for r in rows]


def cancel(run_id: str) -> dict[str, Any]:
    with closing(_conn()) as c:
        c.execute("UPDATE workflow_runs SET status='cancelled',updated_at=? WHERE id=? AND status IN ('queued','running')", (_now(), run_id))
        c.commit()
    result = get_run(run_id)
    if not result:
        raise KeyError(run_id)
    if result.get("status") == "cancelled":
        emit_event("workflow.cancelled", "Workflow run cancelled", f"Run {run_id} was cancelled.", severity="warning", details={"run_id": run_id, "workflow_id": result.get("workflow_id")}, source="workflows")
    return result


def _lookup(obj: Any, path: str, default: Any = "") -> Any:
    current = obj
    for key in [x for x in str(path).split(".") if x]:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current


def _resolve(value, context):
    if isinstance(value, dict):
        return {k: _resolve(v, context) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, context) for v in value]
    if not isinstance(value, str):
        return value

    step_exact = _STEP_TOKEN_RE.fullmatch(value)
    if step_exact:
        return _lookup((context.get("steps") or {}).get(step_exact.group(1), {}), step_exact.group(2), "")
    input_exact = _INPUT_TOKEN_RE.fullmatch(value)
    if input_exact:
        return _lookup(context.get("inputs") or {}, input_exact.group(1), "")

    def step_repl(match):
        val = _lookup((context.get("steps") or {}).get(match.group(1), {}), match.group(2), "")
        return json.dumps(val) if isinstance(val, (dict, list)) else str(val)

    def input_repl(match):
        val = _lookup(context.get("inputs") or {}, match.group(1), "")
        return json.dumps(val) if isinstance(val, (dict, list)) else str(val)

    return _INPUT_TOKEN_RE.sub(input_repl, _STEP_TOKEN_RE.sub(step_repl, value))


def _cancelled(run_id: str) -> bool:
    current = get_run(run_id)
    return not current or current.get("status") == "cancelled"


def _sleep(run_id: str, seconds: float) -> None:
    deadline = time.time() + max(0.0, seconds)
    while time.time() < deadline:
        if _cancelled(run_id):
            raise InterruptedError("workflow cancelled")
        _STOP.wait(min(1.0, max(0.0, deadline - time.time())))


def _execute_step(step, context, owner, run_id: str, checkpoint=None):
    params = _resolve(step.get("with") or {}, context)
    kind = step["type"]
    if kind == "delay":
        seconds = max(0, min(86400, float(params.get("seconds") or 0)))
        _sleep(run_id, seconds)
        return {"seconds": seconds}
    if kind == "job":
        previous = (context.get("steps") or {}).get(step["id"]) or {}
        job = get_job(str(previous.get("job_id") or "")) if previous.get("job_id") else None
        if not job or job.get("status") in {"failed", "cancelled"}:
            job = submit_job(
                str(params.get("kind") or "llm"),
                str(params.get("prompt") or ""),
                params.get("params") or {},
                auto_prepare=bool(params.get("auto_prepare")),
                owner=owner,
            )
            if checkpoint:
                checkpoint({"status": "running", "job_id": job["id"]})
        deadline = time.time() + max(60, int(params.get("timeout_seconds") or 21600))
        while time.time() < deadline:
            if _cancelled(run_id):
                raise InterruptedError("workflow cancelled")
            current = get_job(job["id"])
            if not current:
                raise RuntimeError("workflow job disappeared")
            if current["status"] == "completed":
                return {
                    "job_id": current["id"],
                    "status": "completed",
                    "output_path": current.get("output_path") or "",
                    "node": current.get("node") or "",
                    "workload": current.get("workload") or "",
                }
            if current["status"] in {"failed", "cancelled"}:
                raise RuntimeError(current.get("error") or f"job {current['status']}")
            _STOP.wait(2)
        raise RuntimeError("workflow job timed out")
    if kind == "workload_action":
        action = str(params.get("action") or "restart")
        instance = str(params.get("instance") or "")
        manager = WorkloadManager(load_config(), Registry())
        messages = manager.control(instance, action)
        return {"instance": instance, "action": action, "messages": messages}
    if kind == "universal_deploy":
        result = deploy_universal(params.get("spec") or params)
        return {"instance": result["instance"], "node": result["record"].get("node") or "", "endpoint": result["record"].get("endpoint") or ""}
    if kind == "universal_remove":
        return remove_universal(str(params.get("instance") or ""))
    raise RuntimeError(f"unsupported step {kind}")


def _run_one(row):
    runrow = _decode(row)
    with closing(_conn()) as c:
        wfrow = c.execute("SELECT * FROM workflows WHERE id=?", (runrow["workflow_id"],)).fetchone()
    if not wfrow:
        _finish(runrow["id"], "failed", runrow.get("context") or {}, "workflow definition is missing", runrow.get("current_step") or 0)
        return
    wf = _decode(wfrow)
    steps = wf["definition"]["steps"]
    context = runrow.get("context") or {"steps": {}, "inputs": runrow.get("inputs") or {}}
    start_index = int(runrow.get("current_step") or 0)
    _finish(runrow["id"], "running", context, None, start_index)
    emit_event("workflow.started", f"Workflow started: {wf['name']}", f"Run {runrow['id']} started.", details={"run_id": runrow["id"], "workflow_id": wf["id"], "trigger_type": runrow.get("trigger_type")}, source="workflows")

    for idx in range(start_index, len(steps)):
        if _cancelled(runrow["id"]):
            return
        step = steps[idx]
        retry = step.get("retry") or {"max_attempts": 1, "delay_seconds": 0, "backoff": 1}
        max_attempts = int(retry.get("max_attempts") or 1)
        delay = float(retry.get("delay_seconds") or 0)
        backoff = float(retry.get("backoff") or 1)
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                def checkpoint(partial):
                    previous = dict((context.get("steps") or {}).get(step["id"]) or {})
                    previous.update(partial or {})
                    previous["attempt"] = attempt
                    context.setdefault("steps", {})[step["id"]] = previous
                    _finish(runrow["id"], "running", context, None, idx)

                output = _execute_step(step, context, runrow["owner"], runrow["id"], checkpoint=checkpoint)
                context.setdefault("steps", {})[step["id"]] = {"status": "completed", "attempt": attempt, **(output or {})}
                _finish(runrow["id"], "running", context, None, idx + 1)
                last_error = None
                break
            except InterruptedError:
                return
            except Exception as exc:
                last_error = exc
                context.setdefault("steps", {})[step["id"]] = {"status": "retrying" if attempt < max_attempts else "failed", "attempt": attempt, "error": str(exc)}
                _finish(runrow["id"], "running", context, None, idx)
                if attempt < max_attempts:
                    _sleep(runrow["id"], delay * (backoff ** (attempt - 1)))

        if last_error is not None:
            if step.get("continue_on_error"):
                _finish(runrow["id"], "running", context, None, idx + 1)
                continue
            _finish(runrow["id"], "failed", context, str(last_error), idx)
            emit_event("workflow.failed", f"Workflow failed: {wf['name']}", str(last_error), severity="error", details={"run_id": runrow["id"], "workflow_id": wf["id"], "step": step["id"], "attempts": max_attempts}, source="workflows")
            return

    _finish(runrow["id"], "completed", context, None, len(steps))
    emit_event("workflow.completed", f"Workflow completed: {wf['name']}", f"Run {runrow['id']} completed successfully.", details={"run_id": runrow["id"], "workflow_id": wf["id"]}, source="workflows")


def _finish(run_id, status, context, error, current_step):
    with closing(_conn()) as c:
        c.execute(
            "UPDATE workflow_runs SET status=?,context=?,error=?,current_step=?,updated_at=? WHERE id=?",
            (status, json.dumps(context), error, current_step, _now(), run_id),
        )
        c.commit()


# ---- schedules -----------------------------------------------------------

def _cron_values(field: str, minimum: int, maximum: int, *, sunday_7: bool = False) -> set[int]:
    result: set[int] = set()
    for part in str(field).split(","):
        part = part.strip()
        if not part:
            raise ValueError("empty cron field")
        step = 1
        if "/" in part:
            base, step_raw = part.split("/", 1)
            step = int(step_raw)
            if step <= 0:
                raise ValueError("cron step must be positive")
        else:
            base = part
        if base == "*":
            start, end = minimum, maximum
        elif "-" in base:
            a, b = base.split("-", 1)
            start, end = int(a), int(b)
        else:
            start = end = int(base)
        if sunday_7:
            if start == 7:
                start = 0
            if end == 7:
                end = 0 if start == 0 else 7
        if start < minimum or end > maximum or end < start:
            raise ValueError(f"cron field {field!r} is out of range")
        result.update(range(start, end + 1, step))
    if sunday_7 and 7 in result:
        result.remove(7)
        result.add(0)
    return result


def _cron_matches(dt: datetime, expression: str) -> bool:
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError("cron expression must contain five fields: minute hour day month weekday")
    minutes = _cron_values(fields[0], 0, 59)
    hours = _cron_values(fields[1], 0, 23)
    days = _cron_values(fields[2], 1, 31)
    months = _cron_values(fields[3], 1, 12)
    weekdays = _cron_values(fields[4], 0, 7, sunday_7=True)
    dow = (dt.weekday() + 1) % 7
    return dt.minute in minutes and dt.hour in hours and dt.day in days and dt.month in months and dow in weekdays


def validate_schedule_spec(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if not isinstance(spec, dict):
        raise ValueError("schedule spec must be an object")
    kind = str(spec.get("type") or spec.get("kind") or "interval").lower()
    if kind == "interval":
        every = int(spec.get("every_seconds") or 0)
        if every < 60 or every > 365 * 86400:
            raise ValueError("interval every_seconds must be between 60 seconds and 365 days")
        return kind, {"type": kind, "every_seconds": every}
    if kind == "once":
        raw = str(spec.get("at") or "").strip()
        if not raw:
            raise ValueError("one-time schedule requires at")
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return kind, {"type": kind, "at": dt.astimezone(timezone.utc).isoformat()}
    if kind == "cron":
        expression = str(spec.get("expression") or spec.get("cron") or "").strip()
        tz_name = str(spec.get("timezone") or "UTC").strip()
        try:
            tz = ZoneInfo(tz_name)
        except Exception as exc:
            raise ValueError(f"Unknown timezone: {tz_name}") from exc
        _cron_matches(datetime.now(tz).replace(second=0, microsecond=0), expression)
        return kind, {"type": kind, "expression": expression, "timezone": tz_name}
    raise ValueError("schedule type must be interval, cron, or once")


def _next_schedule(spec: dict[str, Any], *, after: datetime | None = None) -> str | None:
    kind, spec = validate_schedule_spec(spec)
    after = after or datetime.now(timezone.utc)
    if after.tzinfo is None:
        after = after.replace(tzinfo=timezone.utc)
    if kind == "interval":
        return (after.astimezone(timezone.utc) + timedelta(seconds=int(spec["every_seconds"]))).isoformat()
    if kind == "once":
        target = datetime.fromisoformat(spec["at"])
        return target.astimezone(timezone.utc).isoformat() if target > after.astimezone(timezone.utc) else None
    tz = ZoneInfo(spec["timezone"])
    current = after.astimezone(tz).replace(second=0, microsecond=0) + timedelta(minutes=1)
    # Search one leap-year window. A valid five-field cron should hit within this horizon.
    for _ in range(527040):
        if _cron_matches(current, spec["expression"]):
            return current.astimezone(timezone.utc).isoformat()
        current += timedelta(minutes=1)
    raise ValueError("cron schedule has no occurrence within the next year")


def create_schedule(workflow_id: str, spec: dict[str, Any], *, owner: str = "admin", enabled: bool = True) -> dict[str, Any]:
    kind, clean = validate_schedule_spec(spec)
    with closing(_conn()) as c:
        wf = c.execute("SELECT id FROM workflows WHERE id=?", (workflow_id,)).fetchone()
        if not wf:
            raise KeyError(workflow_id)
        ident = "sch-" + uuid.uuid4().hex[:12]
        now = _now()
        next_run = _next_schedule(clean) if enabled else None
        c.execute(
            "INSERT INTO workflow_schedules(id,workflow_id,kind,spec,enabled,owner,next_run_at,last_run_at,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (ident, workflow_id, kind, json.dumps(clean), int(bool(enabled)), owner, next_run, None, now, now),
        )
        c.commit()
        row = c.execute("SELECT * FROM workflow_schedules WHERE id=?", (ident,)).fetchone()
    return _decode(row)


def list_schedules(workflow_id: str = "") -> list[dict[str, Any]]:
    with closing(_conn()) as c:
        if workflow_id:
            rows = c.execute("SELECT * FROM workflow_schedules WHERE workflow_id=? ORDER BY created_at DESC", (workflow_id,)).fetchall()
        else:
            rows = c.execute("SELECT * FROM workflow_schedules ORDER BY next_run_at IS NULL,next_run_at,created_at DESC").fetchall()
    return [_decode(x) for x in rows]


def set_schedule_enabled(schedule_id: str, enabled: bool) -> dict[str, Any]:
    with closing(_conn()) as c:
        row = c.execute("SELECT * FROM workflow_schedules WHERE id=?", (schedule_id,)).fetchone()
        if not row:
            raise KeyError(schedule_id)
        item = _decode(row)
        next_run = _next_schedule(item["spec"]) if enabled else None
        c.execute("UPDATE workflow_schedules SET enabled=?,next_run_at=?,updated_at=? WHERE id=?", (int(bool(enabled)), next_run, _now(), schedule_id))
        c.commit()
        row = c.execute("SELECT * FROM workflow_schedules WHERE id=?", (schedule_id,)).fetchone()
    return _decode(row)


def delete_schedule(schedule_id: str) -> bool:
    with closing(_conn()) as c:
        cur = c.execute("DELETE FROM workflow_schedules WHERE id=?", (schedule_id,))
        c.commit()
        return cur.rowcount > 0


def _queue_due_schedules() -> None:
    now_iso = _now()
    with closing(_conn()) as c:
        rows = c.execute("SELECT * FROM workflow_schedules WHERE enabled=1 AND next_run_at IS NOT NULL AND next_run_at<=? ORDER BY next_run_at ASC LIMIT 20", (now_iso,)).fetchall()
    for row in rows:
        item = _decode(row)
        try:
            run(item["workflow_id"], inputs={"schedule_id": item["id"], "scheduled_for": item.get("next_run_at")}, owner=item.get("owner") or "automation", trigger_type="schedule", trigger_id=item["id"])
            next_run = _next_schedule(item["spec"], after=datetime.now(timezone.utc))
            enabled = 1 if next_run else 0
            with closing(_conn()) as c:
                c.execute("UPDATE workflow_schedules SET enabled=?,last_run_at=?,next_run_at=?,updated_at=? WHERE id=?", (enabled, now_iso, next_run, now_iso, item["id"]))
                c.commit()
        except Exception as exc:
            emit_event("workflow.schedule_failed", "Workflow schedule failed", str(exc), severity="error", details={"schedule_id": item["id"], "workflow_id": item["workflow_id"]}, source="workflows")
            # Avoid a hot loop while retaining the schedule for operator review.
            with closing(_conn()) as c:
                c.execute("UPDATE workflow_schedules SET next_run_at=?,updated_at=? WHERE id=?", ((datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(), _now(), item["id"]))
                c.commit()


# ---- inbound webhook triggers -------------------------------------------

def create_hook(workflow_id: str, *, name: str = "Webhook", owner: str = "admin", enabled: bool = True) -> dict[str, Any]:
    plain = secret_token(24)
    digest = hashlib.sha256(plain.encode("utf-8")).hexdigest()
    with closing(_conn()) as c:
        wf = c.execute("SELECT id FROM workflows WHERE id=?", (workflow_id,)).fetchone()
        if not wf:
            raise KeyError(workflow_id)
        ident = "hook-" + uuid.uuid4().hex[:12]
        now = _now()
        c.execute(
            "INSERT INTO workflow_hooks(id,workflow_id,name,secret_hash,enabled,owner,last_run_at,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (ident, workflow_id, str(name or "Webhook")[:100], digest, int(bool(enabled)), owner, None, now, now),
        )
        c.commit()
        row = c.execute("SELECT * FROM workflow_hooks WHERE id=?", (ident,)).fetchone()
    public = _public_hook(row)
    public["secret"] = plain
    return public


def _public_hook(row) -> dict[str, Any]:
    data = dict(row)
    data.pop("secret_hash", None)
    data["enabled"] = bool(data.get("enabled"))
    data["path"] = f"/hooks/{data['id']}"
    return data


def list_hooks(workflow_id: str = "") -> list[dict[str, Any]]:
    with closing(_conn()) as c:
        if workflow_id:
            rows = c.execute("SELECT * FROM workflow_hooks WHERE workflow_id=? ORDER BY created_at DESC", (workflow_id,)).fetchall()
        else:
            rows = c.execute("SELECT * FROM workflow_hooks ORDER BY created_at DESC").fetchall()
    return [_public_hook(x) for x in rows]


def delete_hook(hook_id: str) -> bool:
    with closing(_conn()) as c:
        cur = c.execute("DELETE FROM workflow_hooks WHERE id=?", (hook_id,))
        c.commit()
        return cur.rowcount > 0


def fire_hook(hook_id: str, secret: str, inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    with closing(_conn()) as c:
        row = c.execute("SELECT * FROM workflow_hooks WHERE id=?", (hook_id,)).fetchone()
    if not row or not bool(row["enabled"]):
        raise KeyError(hook_id)
    expected = str(row["secret_hash"] or "")
    actual = hashlib.sha256(str(secret or "").encode("utf-8")).hexdigest()
    if not secret or not hmac.compare_digest(expected, actual):
        raise PermissionError("invalid webhook secret")
    result = run(row["workflow_id"], inputs=inputs or {}, owner=row["owner"] or "webhook", trigger_type="webhook", trigger_id=hook_id)
    with closing(_conn()) as c:
        c.execute("UPDATE workflow_hooks SET last_run_at=?,updated_at=? WHERE id=?", (_now(), _now(), hook_id))
        c.commit()
    return result


def _loop():
    # Restart recovery: resume runs that were executing when the controller stopped.
    with closing(_conn()) as c:
        c.execute("UPDATE workflow_runs SET status='queued',updated_at=? WHERE status='running'", (_now(),))
        c.commit()
    while not _STOP.is_set():
        try:
            _queue_due_schedules()
        except Exception as exc:
            emit_event("workflow.scheduler_error", "Workflow scheduler error", str(exc), severity="error", source="workflows")
        with closing(_conn()) as c:
            row = c.execute("SELECT * FROM workflow_runs WHERE status='queued' ORDER BY created_at ASC LIMIT 1").fetchone()
        if row:
            try:
                _run_one(row)
            except Exception as exc:
                decoded = _decode(row)
                _finish(decoded["id"], "failed", decoded.get("context") or {}, str(exc), decoded.get("current_step") or 0)
                emit_event("workflow.failed", "Workflow runner failed", str(exc), severity="error", details={"run_id": decoded["id"], "workflow_id": decoded.get("workflow_id")}, source="workflows")
        else:
            _STOP.wait(1)


def start():
    global _THREAD
    if _THREAD and _THREAD.is_alive():
        return
    _STOP.clear()
    _THREAD = threading.Thread(target=_loop, name="dgxcc-workflows", daemon=True)
    _THREAD.start()


def stop():
    _STOP.set()
