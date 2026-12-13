from __future__ import annotations
from typing import Any, Dict, List
import requests
from ..base import BaseProviderAdapter, KeySlot, ModelCandidate, ModelRequest, ModelResponse, TaskType
from ..errors import classify_http_error


class CohereAdapter(BaseProviderAdapter):
    provider_name = "cohere"
    base_url = "https://api.cohere.com"

    def list_models(self, key_slot: KeySlot, timeout: int = 20) -> List[ModelCandidate]:
        try:
            r = requests.get(f"{self.base_url}/v1/models", headers={"Authorization": f"Bearer {key_slot.secret}"}, timeout=timeout)
        except requests.RequestException as e:
            raise classify_http_error(None, str(e), provider=self.provider_name)
        if r.status_code != 200:
            raise classify_http_error(r.status_code, r.text, dict(r.headers), provider=self.provider_name)

        out: List[ModelCandidate] = []
        for m in r.json().get("models", []):
            mid = m.get("name", "")
            endpoints = m.get("endpoints", [])
            if "chat" not in endpoints:
                continue
            low = mid.lower()
            if "embed" in low or "rerank" in low or "vision" in low:
                continue
            prio = 55 if "command-a" in low else 65
            out.append(ModelCandidate(
                provider="cohere",
                model_id=mid,
                tasks=[TaskType.SCRIPT.value, TaskType.ANALYTICS.value],
                supports_vision=False,
                free_tier=True,
                priority=prio,
            ))
        return out

    def generate(self, key_slot: KeySlot, model_id: str, request: ModelRequest) -> ModelResponse:
        messages: List[Dict[str, Any]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        try:
            r = requests.post(
                f"{self.base_url}/v2/chat",
                headers={"Authorization": f"Bearer {key_slot.secret}", "Content-Type": "application/json"},
                json={"model": model_id, "messages": messages, "max_tokens": request.max_tokens, "temperature": request.temperature},
                timeout=request.timeout_sec,
            )
        except requests.RequestException as e:
            raise classify_http_error(None, str(e), provider=self.provider_name, model_id=model_id)
        if r.status_code != 200:
            raise classify_http_error(r.status_code, r.text, dict(r.headers), provider=self.provider_name, model_id=model_id)
        data = r.json()
        parts = data.get("message", {}).get("content", [])
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        return ModelResponse(
            text=text,
            provider=self.provider_name,
            model_id=model_id,
            key_alias=key_slot.alias,
            project_id=key_slot.project_id,
            usage=data.get("usage", {}),
        )
