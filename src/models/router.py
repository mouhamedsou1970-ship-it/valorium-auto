from __future__ import annotations
import random
import time
from typing import Callable, Dict, List, Optional
from .base import BaseProviderAdapter, KeySlot, ModelRequest, ModelResponse
from .circuit_breaker import CircuitBreakerManager
from .discovery import ModelDiscovery
from .errors import (
    AllModelsExhaustedError,
    AuthForbiddenError,
    BadRequestError,
    InvalidOutputError,
    ModelNotFoundError,
    RateLimitDailyError,
    RateLimitMinuteError,
    TransientServerError,
)
from .state_store import StateStore
from .validators import validate_json_output


class ModelRouter:
    """
    Unified model router with:
    - Provider activation by available keys only
    - Dynamic model list from models.yaml
    - Per-project quota tracking for Gemini
    - Per-error handling (429 min, 429 daily, 500/503/timeout, 401/403, 404, 400)
    - Persistent per-model circuit breaker
    - Output validation (JSON schema + code execution)
    """

    def __init__(
        self,
        adapters: Dict[str, BaseProviderAdapter],
        slots_by_provider: Dict[str, List[KeySlot]],
        store: StateStore,
        discovery: ModelDiscovery,
        notifier=None,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
        max_minute_wait_sec: float = 65.0,
    ):
        self.adapters = adapters
        self.slots_by_provider = slots_by_provider
        self.store = store
        self.cb = CircuitBreakerManager(store)
        self.discovery = discovery
        self.notifier = notifier
        self.sleep = sleep_fn
        self.jitter = jitter_fn
        self.max_minute_wait_sec = max_minute_wait_sec

    def _quota_scope(self, provider: str, key_slot: KeySlot, model_id: str) -> str:
        # Gemini quotas are per-project, not per-key
        if provider == "gemini":
            return f"gemini:{key_slot.project_id}:{model_id}"
        return f"{provider}:{key_slot.alias}:{model_id}"

    def _validate_response(self, resp: ModelResponse, request: ModelRequest) -> None:
        if request.json_schema is not None:
            validate_json_output(resp.text, request.json_schema)
        if request.code_validator is not None:
            request.code_validator(resp.text)

    def _notify(self, msg: str) -> None:
        if self.notifier is not None:
            try:
                self.notifier.send(msg)
            except Exception:
                pass

    def call(self, request: ModelRequest) -> ModelResponse:
        tasks_map = self.discovery.load_or_discover(self.slots_by_provider)
        candidates = list(tasks_map.get(request.task.value, []))
        if not candidates:
            raise AllModelsExhaustedError(f"No models configured for task '{request.task.value}'")

        refreshed_providers = set()
        tried_models = set()
        errors_log: List[str] = []

        idx = 0
        while idx < len(candidates):
            cand = candidates[idx]
            idx += 1
            provider = cand["provider"]
            model_id = cand["model_id"]
            model_key = f"{provider}:{model_id}"
            if model_key in tried_models:
                continue
            tried_models.add(model_key)
            adapter = self.adapters.get(provider)
            key_slots = self.slots_by_provider.get(provider, [])
            if not adapter or not key_slots:
                continue

            if not self.cb.allow_request(model_key):
                errors_log.append(f"{model_key}: circuit OPEN")
                continue

            break_model = False
            for ks in key_slots:
                if break_model:
                    break
                if self.store.is_key_disabled(ks.alias):
                    continue
                scope = self._quota_scope(provider, ks, model_id)
                if self.store.is_exhausted(scope):
                    errors_log.append(f"{scope}: daily exhausted")
                    continue

                # Execute with per-error policy
                transient_attempts = 0
                minute_429_retried = False
                while True:
                    try:
                        resp = adapter.generate(ks, model_id, request)
                        self._validate_response(resp, request)
                        self.cb.record_success(model_key)
                        return resp

                    except BadRequestError as e:
                        # 400: never repeat the same request
                        errors_log.append(f"{model_key} ({ks.alias}): 400 non-retryable")
                        raise

                    except AuthForbiddenError as e:
                        # 401/403: disable key and alert user (masked)
                        self.store.disable_key(ks.alias, str(e))
                        self._notify(
                            f"⚠️ Valorium Alert: API key '{ks.alias}' ({ks.masked()}) "
                            f"for provider '{provider}' returned {e.status_code} and was disabled."
                        )
                        errors_log.append(f"{ks.alias}: disabled ({e.status_code})")
                        break  # try next key_slot

                    except RateLimitDailyError as e:
                        # 429 daily: mark model/project exhausted until reset and move on
                        self.store.mark_exhausted(scope, e.reset_at_iso)
                        errors_log.append(f"{scope}: daily 429 until {e.reset_at_iso}")
                        break  # try next key_slot / project / model

                    except RateLimitMinuteError as e:
                        # 429 minute: wait Retry-After then retry once
                        if not minute_429_retried and e.retry_after_sec <= self.max_minute_wait_sec:
                            minute_429_retried = True
                            self.sleep(e.retry_after_sec)
                            continue
                        errors_log.append(f"{scope}: minute 429")
                        break

                    except ModelNotFoundError as e:
                        # 404: re-discover models for this provider once per call
                        errors_log.append(f"{model_key}: 404")
                        if provider not in refreshed_providers:
                            refreshed_providers.add(provider)
                            updated = self.discovery.refresh_provider(provider, self.slots_by_provider)
                            candidates = list(updated.get(request.task.value, []))
                            idx = 0
                        break

                    except (TransientServerError, InvalidOutputError) as e:
                        # 500/503/timeout or corrupted output:
                        # TransientServerError -> 3 retries with exponential backoff + jitter
                        if isinstance(e, TransientServerError) and transient_attempts < 3:
                            delay = (2 ** transient_attempts) + self.jitter(0.1, 0.7)
                            transient_attempts += 1
                            self.sleep(delay)
                            continue
                        self.cb.record_failure(model_key)
                        errors_log.append(f"{model_key} ({ks.alias}): {type(e).__name__}: {e}")
                        if isinstance(e, InvalidOutputError):
                            break_model = True
                        break

        raise AllModelsExhaustedError(f"All models failed for {request.task.value}: {'; '.join(errors_log[-5:])}")
