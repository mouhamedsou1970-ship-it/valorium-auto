from __future__ import annotations
from typing import Any, Dict, List
import requests
from ..base import BaseProviderAdapter, KeySlot, ModelCandidate, ModelRequest, ModelResponse
from ..errors import classify_http_error


class OpenAICompatAdapter(BaseProviderAdapter):
    base_url: str = ""
    extra_headers: Dict[str, str] = {}

    def _headers(self, key_slot: KeySlot) -> Dict[str, str]:
        h = {
            "Authorization": f"Bearer {key_slot.secret}",
            "Content-Type": "application/json",
        }
        h.update(self.extra_headers)
        return h

    def _raw_models(self, key_slot: KeySlot, timeout: int = 20) -> List[Dict[str, Any]]:
        try:
            r = requests.get(f"{self.base_url}/models", headers=self._headers(key_slot), timeout=timeout)
        except requests.RequestException as e:
            raise classify_http_error(None, str(e), provider=self.provider_name)
        if r.status_code != 200:
            raise classify_http_error(r.status_code, r.text, dict(r.headers), provider=self.provider_name)
        return r.json().get("data", [])

    def generate(self, key_slot: KeySlot, model_id: str, request: ModelRequest) -> ModelResponse:
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})

        if request.images_b64:
            content: List[Dict[str, Any]] = [{"type": "text", "text": request.prompt}]
            for b64 in request.images_b64:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": request.prompt})

        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        try:
            r = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(key_slot),
                json=payload,
                timeout=request.timeout_sec,
            )
        except requests.RequestException as e:
            raise classify_http_error(None, str(e), provider=self.provider_name, model_id=model_id)

        if r.status_code != 200:
            raise classify_http_error(r.status_code, r.text, dict(r.headers), provider=self.provider_name, model_id=model_id)

        data = r.json()
        choices = data.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message", {})
            text = msg.get("content") or ""
        return ModelResponse(
            text=text,
            provider=self.provider_name,
            model_id=model_id,
            key_alias=key_slot.alias,
            project_id=key_slot.project_id,
            usage=data.get("usage", {}),
        )
