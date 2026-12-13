from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict


class StateStore:
    """Persists circuit breakers, exhausted quotas, and disabled keys across runs (zero secrets stored)."""

    def __init__(self, path: str = "state/model_state.json"):
        self.path = path
        self.data: Dict[str, Any] = {
            "disabled_keys": {},      # key_alias -> {"reason": ..., "at": iso}
            "exhausted_until": {},    # scope_id (e.g. "gemini:proj_1:model" or "groq:model") -> iso
            "circuit_breakers": {},   # model_key -> {"state": "CLOSED|OPEN|HALF_OPEN", "failures": int, "cooldown_until": iso}
        }
        self.load()

    def load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    for k in self.data:
                        if k in loaded and isinstance(loaded[k], dict):
                            self.data[k] = loaded[k]
            except Exception:
                pass

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    def is_key_disabled(self, key_alias: str) -> bool:
        return key_alias in self.data["disabled_keys"]

    def disable_key(self, key_alias: str, reason: str) -> None:
        self.data["disabled_keys"][key_alias] = {
            "reason": reason[:200],
            "at": datetime.now(timezone.utc).isoformat(),
        }
        self.save()

    def is_exhausted(self, scope_id: str, now: datetime | None = None) -> bool:
        iso = self.data["exhausted_until"].get(scope_id)
        if not iso:
            return False
        now = now or datetime.now(timezone.utc)
        try:
            reset_dt = datetime.fromisoformat(iso)
            if reset_dt.tzinfo is None:
                reset_dt = reset_dt.replace(tzinfo=timezone.utc)
            if now < reset_dt:
                return True
            # Expired -> clear
            self.data["exhausted_until"].pop(scope_id, None)
            self.save()
            return False
        except Exception:
            return False

    def mark_exhausted(self, scope_id: str, reset_at_iso: str) -> None:
        self.data["exhausted_until"][scope_id] = reset_at_iso
        self.save()
