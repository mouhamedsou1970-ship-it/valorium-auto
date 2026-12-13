from __future__ import annotations
from datetime import datetime, timedelta, timezone
from typing import Optional


class ModelLayerError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None, provider: str = "", model_id: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.provider = provider
        self.model_id = model_id


class RateLimitMinuteError(ModelLayerError):
    """429 RPM/TPM: wait Retry-After seconds then retry."""
    def __init__(self, message: str, retry_after_sec: float = 15.0, **kwargs):
        super().__init__(message, status_code=429, **kwargs)
        self.retry_after_sec = max(0.0, float(retry_after_sec))


class RateLimitDailyError(ModelLayerError):
    """429 RPD/TPD: mark model/project exhausted until reset_at, then switch."""
    def __init__(self, message: str, reset_at_iso: str = "", **kwargs):
        super().__init__(message, status_code=429, **kwargs)
        self.reset_at_iso = reset_at_iso or default_daily_reset_iso(kwargs.get("provider", ""))


class TransientServerError(ModelLayerError):
    """500 / 503 / Timeout: retry 3x with exponential backoff + jitter, then fallback."""
    pass


class AuthForbiddenError(ModelLayerError):
    """401 / 403: disable key and alert user."""
    pass


class ModelNotFoundError(ModelLayerError):
    """404: trigger model re-discovery for provider."""
    pass


class BadRequestError(ModelLayerError):
    """400: never retry the exact same request."""
    pass


class InvalidOutputError(ModelLayerError):
    """Corrupted/schema-invalid/unrunnable output counts as failure."""
    pass


class AllModelsExhaustedError(ModelLayerError):
    """Raised when every candidate model/provider fails or is tripped."""
    pass


def default_daily_reset_iso(provider: str) -> str:
    now = datetime.now(timezone.utc)
    if provider == "gemini":
        # Midnight Pacific Time (UTC-8 standard / conservative +1h buffer)
        pt = timezone(timedelta(hours=-8))
        now_pt = now.astimezone(pt)
        next_mid_pt = (now_pt + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
        return next_mid_pt.astimezone(timezone.utc).isoformat()
    # Midnight UTC for OpenRouter / Groq / others
    next_mid_utc = (now + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return next_mid_utc.isoformat()


def classify_http_error(
    status_code: Optional[int],
    body_text: str,
    headers: Optional[dict] = None,
    provider: str = "",
    model_id: str = "",
) -> ModelLayerError:
    headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    low = (body_text or "").lower()

    if status_code is None:
        return TransientServerError(f"Network/timeout error: {body_text}", status_code=None, provider=provider, model_id=model_id)

    if status_code in (401, 403):
        return AuthForbiddenError(f"Auth/Permission error ({status_code})", status_code=status_code, provider=provider, model_id=model_id)

    if status_code == 404 or status_code == 410:
        return ModelNotFoundError(f"Model not found/gone ({status_code}): {model_id}", status_code=status_code, provider=provider, model_id=model_id)

    if status_code == 400:
        if "interactions api" in low or "not supported" in low:
            return ModelNotFoundError(f"Unsupported endpoint ({model_id})", status_code=400, provider=provider, model_id=model_id)
        return BadRequestError(f"Bad request (400): {body_text[:200]}", status_code=400, provider=provider, model_id=model_id)

    if status_code == 429:
        # Distinguish daily quota exhaustion vs per-minute rate limit
        daily_markers = [
            "per day", "rpd", "tpd", "daily", "quota exceeded for quota metric",
            "free-models-per-day", "insufficient balance", "suspended", "monthly",
        ]
        if any(m in low for m in daily_markers):
            return RateLimitDailyError(
                f"Daily quota exhausted (429): {body_text[:180]}",
                reset_at_iso=default_daily_reset_iso(provider),
                provider=provider,
                model_id=model_id,
            )
        retry_after = 15.0
        if "retry-after" in headers:
            try:
                retry_after = float(headers["retry-after"])
            except ValueError:
                retry_after = 15.0
        return RateLimitMinuteError(
            f"Minute rate limit (429): retry after {retry_after}s",
            retry_after_sec=retry_after,
            provider=provider,
            model_id=model_id,
        )

    if status_code in (500, 502, 503, 504, 529):
        return TransientServerError(f"Server error ({status_code})", status_code=status_code, provider=provider, model_id=model_id)

    return TransientServerError(f"Unexpected HTTP {status_code}: {body_text[:160]}", status_code=status_code, provider=provider, model_id=model_id)
