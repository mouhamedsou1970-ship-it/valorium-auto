from __future__ import annotations
from datetime import datetime, timedelta, timezone
from .state_store import StateStore


class CircuitBreakerManager:
    """Per-model circuit breaker with persistent CLOSED / OPEN / HALF_OPEN states."""

    def __init__(self, store: StateStore, failure_threshold: int = 3, cooldown_seconds: int = 600):
        self.store = store
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds

    def _entry(self, model_key: str) -> dict:
        cb = self.store.data["circuit_breakers"].setdefault(
            model_key,
            {"state": "CLOSED", "failures": 0, "cooldown_until": ""},
        )
        return cb

    def allow_request(self, model_key: str, now: datetime | None = None) -> bool:
        now = now or datetime.now(timezone.utc)
        cb = self._entry(model_key)
        state = cb.get("state", "CLOSED")
        if state == "CLOSED":
            return True
        if state == "OPEN":
            until_iso = cb.get("cooldown_until", "")
            if until_iso:
                try:
                    until_dt = datetime.fromisoformat(until_iso)
                    if until_dt.tzinfo is None:
                        until_dt = until_dt.replace(tzinfo=timezone.utc)
                    if now < until_dt:
                        return False
                except Exception:
                    pass
            cb["state"] = "HALF_OPEN"
            self.store.save()
            return True
        # HALF_OPEN allows a single probe
        return True

    def record_success(self, model_key: str) -> None:
        cb = self._entry(model_key)
        cb["state"] = "CLOSED"
        cb["failures"] = 0
        cb["cooldown_until"] = ""
        self.store.save()

    def record_failure(self, model_key: str, now: datetime | None = None) -> str:
        now = now or datetime.now(timezone.utc)
        cb = self._entry(model_key)
        cb["failures"] = int(cb.get("failures", 0)) + 1
        if cb["state"] == "HALF_OPEN" or cb["failures"] >= self.failure_threshold:
            cb["state"] = "OPEN"
            cb["cooldown_until"] = (now + timedelta(seconds=self.cooldown_seconds)).isoformat()
        self.store.save()
        return cb["state"]

    def get_state(self, model_key: str) -> str:
        return self._entry(model_key).get("state", "CLOSED")
