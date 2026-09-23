from __future__ import annotations
from datetime import datetime, timezone
import copy
import shutil
import threading
from .paths import STATE_FILE, ensure_dirs
from .util import atomic_json, load_json

DEFAULT_STATE = {
    "schema": 2,
    "active_profile": None,
    "installations": {},
    "models": {},
    "history": [],
    "legacy_assets": {},
    "legacy_scan": {},
    "workers": {},
    "registry_quarantine": {},
    "node_health": {},
}

_PROCESS_LOCK = threading.RLock()


class Registry:
    def __init__(self):
        self._lock = _PROCESS_LOCK
        ensure_dirs()
        raw = load_json(STATE_FILE, {})
        self.state = raw if isinstance(raw, dict) else {}
        changed = self._normalize_state()
        if changed:
            self._backup_pre_migration_state(raw)
            self.save()

    def _backup_pre_migration_state(self, raw):
        """Keep one copy of the pre-3.4.4 registry before self-healing it."""
        try:
            backup = STATE_FILE.with_name("state.pre-v3.4.4.json")
            if backup.exists():
                return
            if STATE_FILE.exists():
                shutil.copy2(STATE_FILE, backup)
            else:
                atomic_json(backup, raw if isinstance(raw, dict) else {"legacy_raw": repr(raw)})
        except Exception:
            # Registry repair must not fail just because the backup could not be written.
            pass

    def _quarantine(self, section, key, value):
        q = self.state.setdefault("registry_quarantine", {})
        bucket = q.setdefault(section, {})
        try:
            copy.deepcopy(value)
            bucket[str(key)] = value
        except Exception:
            bucket[str(key)] = repr(value)

    def _normalize_state(self):
        """Migrate older/malformed registry shapes without discarding user data.

        Several early v3 builds trusted every persisted value to already be a dict.
        A legacy/string value could therefore crash profile commit or rollback with
        ``'str' object has no attribute 'get'`` after the actual workload had
        successfully started. v3.4.4 canonicalizes those records up front.
        """
        changed = False

        for key, default in DEFAULT_STATE.items():
            if key not in self.state:
                self.state[key] = copy.deepcopy(default)
                changed = True

        if not isinstance(self.state.get("registry_quarantine"), dict):
            old = self.state.get("registry_quarantine")
            self.state["registry_quarantine"] = {"previous_value": repr(old)}
            changed = True

        # Installations must be a mapping of ID -> mapping. Malformed legacy
        # records are quarantined rather than deleted silently.
        installations = self.state.get("installations")
        if not isinstance(installations, dict):
            self._quarantine("installations_container", "value", installations)
            self.state["installations"] = {}
            installations = self.state["installations"]
            changed = True
        for ident, rec in list(installations.items()):
            if not isinstance(rec, dict):
                self._quarantine("installations", ident, rec)
                installations.pop(ident, None)
                changed = True

        # Model metadata changed over the v3 series. Canonicalize strings/lists
        # and preserve the original value for auditability.
        models = self.state.get("models")
        if not isinstance(models, dict):
            self._quarantine("models_container", "value", models)
            self.state["models"] = {}
            models = self.state["models"]
            changed = True
        for model, meta in list(models.items()):
            normalized = self._normalize_model_meta(meta)
            if normalized != meta:
                self._quarantine("models", model, meta)
                models[model] = normalized
                changed = True

        # Remaining top-level collections should have predictable shapes.
        if not isinstance(self.state.get("history"), list):
            self._quarantine("history", "value", self.state.get("history"))
            self.state["history"] = []
            changed = True
        for key in ("legacy_assets", "legacy_scan", "workers", "node_health"):
            if not isinstance(self.state.get(key), dict):
                self._quarantine(key, "value", self.state.get(key))
                self.state[key] = {}
                changed = True

        if self.state.get("schema") != DEFAULT_STATE["schema"]:
            self.state["schema"] = DEFAULT_STATE["schema"]
            changed = True

        if changed:
            self.state["history"].append({
                "time": datetime.now(timezone.utc).isoformat(),
                "action": "registry_self_heal",
                "details": {
                    "target_schema": DEFAULT_STATE["schema"],
                    "quarantine_sections": sorted(self.state.get("registry_quarantine", {}).keys()),
                },
            })
            self.state["history"] = self.state["history"][-500:]
        return changed

    @staticmethod
    def _normalize_model_meta(meta):
        base = {
            "owners": [],
            "path": "",
            "node": "",
            "external": True,
            "last_used": None,
        }
        if isinstance(meta, dict):
            out = dict(base)
            out.update(meta)
            owners = out.get("owners", [])
            if isinstance(owners, str):
                owners = [owners] if owners else []
            elif not isinstance(owners, list):
                try:
                    owners = list(owners)
                except Exception:
                    owners = []
            out["owners"] = [str(x) for x in owners if x is not None]
            out["path"] = str(out.get("path") or "")
            out["node"] = str(out.get("node") or "")
            out["external"] = bool(out.get("external", False))
            return out
        if isinstance(meta, list):
            out = dict(base)
            out["owners"] = [str(x) for x in meta if x is not None]
            out["legacy_value"] = meta
            return out
        if isinstance(meta, str):
            out = dict(base)
            stripped = meta.strip()
            if stripped.startswith(("/", "~", "$HOME")):
                out["path"] = stripped
            out["legacy_value"] = meta
            return out
        out = dict(base)
        out["legacy_value"] = repr(meta)
        return out

    def save(self):
        with self._lock:
            atomic_json(STATE_FILE, self.state)

    def event(self, action, details=None):
        with self._lock:
            history = self.state.setdefault("history", [])
            if not isinstance(history, list):
                history = []
                self.state["history"] = history
            history.append({
                "time": datetime.now(timezone.utc).isoformat(),
                "action": action,
                "details": details or {},
            })
            self.state["history"] = history[-500:]
            self.save()

    def install(self, ident, record):
        with self._lock:
            if not isinstance(self.state.get("installations"), dict):
                self._quarantine("installations_container", "runtime_value", self.state.get("installations"))
                self.state["installations"] = {}
            rec = dict(record)
            rec["installed_at"] = datetime.now(timezone.utc).isoformat()
            self.state["installations"][ident] = rec
            self.event("install", {"id": ident})

    def remove(self, ident):
        with self._lock:
            installations = self.state.setdefault("installations", {})
            if isinstance(installations, dict):
                installations.pop(ident, None)
            self.event("remove", {"id": ident})

    def set_profile(self, profile):
        with self._lock:
            self.state["active_profile"] = profile
            self.event("profile", {"id": profile})

    def model_ref(self, model, owner, path="", node="", external=False):
        with self._lock:
            models = self.state.setdefault("models", {})
            if not isinstance(models, dict):
                self._quarantine("models_container", "runtime_value", models)
                models = {}
                self.state["models"] = models

            current = models.get(model)
            if current is None:
                entry = self._normalize_model_meta({})
            elif not isinstance(current, dict):
                self._quarantine("models", model, current)
                entry = self._normalize_model_meta(current)
            else:
                entry = self._normalize_model_meta(current)

            if owner not in entry["owners"]:
                entry["owners"].append(owner)
            if path:
                entry["path"] = path
            if node:
                entry["node"] = node
            # A current v3 reference means this is no longer purely external.
            entry["external"] = bool(entry.get("external") and external)
            entry["last_used"] = datetime.now(timezone.utc).isoformat()
            models[model] = entry
            self.save()

    def model_unref(self, model, owner):
        with self._lock:
            models = self.state.setdefault("models", {})
            if not isinstance(models, dict):
                return
            entry = models.get(model)
            if entry is None:
                return
            if not isinstance(entry, dict):
                self._quarantine("models", model, entry)
                entry = self._normalize_model_meta(entry)
                models[model] = entry
            owners = entry.get("owners", [])
            if owner in owners:
                owners.remove(owner)
            entry["owners"] = owners
            self.save()
