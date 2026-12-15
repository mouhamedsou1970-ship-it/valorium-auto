from __future__ import annotations
import base64
from typing import Any, Dict, List
import requests
from ..base import BaseProviderAdapter, KeySlot, ModelCandidate, ModelRequest, ModelResponse, TaskType
from ..errors import classify_http_error


class GeminiAdapter(BaseProviderAdapter):
    provider_name = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def list_models(self, key_slot: KeySlot, timeout: int = 20) -> List[ModelCandidate]:
        try:
            r = requests.get(f"{self.base_url}/models", params={"key": key_slot.secret}, timeout=timeout)
        except requests.RequestException as e:
            raise classify_http_error(None, str(e), provider=self.provider_name)
        if r.status_code != 200:
            raise classify_http_error(r.status_code, r.text, dict(r.headers), provider=self.provider_name)

        out: List[ModelCandidate] = []
        for m in r.json().get("models", []):
            mid = m.get("name", "").split("/")[-1]
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue
            low = mid.lower()
            # Exclude paid-only / deprecated / image-only models on free tier
            if any(x in low for x in ["nano-banana", "imagen", "veo", "embedding", "aqa", "2.0-flash", "2.5-pro", "-image", "image-", "research", "decision", "robotics", "computer-use"]):
                continue
            if "tts" in low:
                # Gemini 2.5 Flash Preview TTS is free; Pro TTS is paid-only
                if "pro" in low:
                    continue
                tts_prio = 5 if "3.8-flash-tts" in low else (8 if "3.8-flash-lite-tts" in low else 15)
                out.append(ModelCandidate(
                    provider="gemini", model_id=mid, tasks=[TaskType.TTS.value],
                    supports_tts=True, free_tier=True, priority=tts_prio
                ))
                continue
            if any(x in low for x in ["3.1-pro", "4-carbon", "4-neon"]):
                continue

            is_vision = "gemma" not in low or "4" in low
            prio = 10 if "3.5-flash-lite" in low else (15 if "3.1-flash-lite" in low else (25 if "flash" in low else 35))
            tasks = [TaskType.SCRIPT.value, TaskType.DRAW_CODE.value, TaskType.ANALYTICS.value]
            if is_vision:
                tasks.append(TaskType.VISUAL_CRITIC.value)
            out.append(ModelCandidate(
                provider="gemini", model_id=mid, tasks=tasks,
                supports_vision=is_vision, free_tier=True, priority=prio
            ))
        return out

    def generate(self, key_slot: KeySlot, model_id: str, request: ModelRequest) -> ModelResponse:
        parts: List[Dict[str, Any]] = []
        if request.task == TaskType.TTS:
            parts.append({"text": f"Read aloud clearly in Arabic: {request.prompt}"})
            payload: Dict[str, Any] = {
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": request.voice_name or "Kore"}}
                    },
                },
            }
        else:
            if request.system_prompt:
                parts.append({"text": request.system_prompt})
            parts.append({"text": request.prompt})
            for b64 in request.images_b64:
                parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
            gen_cfg: Dict[str, Any] = {
                "maxOutputTokens": request.max_tokens,
                "temperature": request.temperature,
            }
            if request.json_schema is not None:
                gen_cfg["responseMimeType"] = "application/json"
                gen_cfg["responseJsonSchema"] = request.json_schema
            payload = {
                "contents": [{"parts": parts}],
                "generationConfig": gen_cfg,
            }

        try:
            r = requests.post(
                f"{self.base_url}/models/{model_id}:generateContent",
                params={"key": key_slot.secret},
                json=payload,
                timeout=request.timeout_sec,
            )
        except requests.RequestException as e:
            raise classify_http_error(None, str(e), provider=self.provider_name, model_id=model_id)

        if r.status_code != 200:
            raise classify_http_error(r.status_code, r.text, dict(r.headers), provider=self.provider_name, model_id=model_id)

        data = r.json()
        cands = data.get("candidates") or []
        if not cands:
            raise classify_http_error(500, "Empty candidates in Gemini response", provider=self.provider_name, model_id=model_id)

        res_parts = cands[0].get("content", {}).get("parts", [])
        if request.task == TaskType.TTS:
            for p in res_parts:
                if "inlineData" in p:
                    raw_b64 = p["inlineData"].get("data", "")
                    mime = p["inlineData"].get("mimeType", "audio/pcm")
                    return ModelResponse(
                        audio_bytes=base64.b64decode(raw_b64),
                        audio_mime=mime,
                        provider=self.provider_name,
                        model_id=model_id,
                        key_alias=key_slot.alias,
                        project_id=key_slot.project_id,
                        usage=data.get("usageMetadata", {}),
                    )
            raise classify_http_error(500, "No audio inlineData returned by Gemini TTS", provider=self.provider_name, model_id=model_id)

        text = "".join(p.get("text", "") for p in res_parts)
        return ModelResponse(
            text=text,
            provider=self.provider_name,
            model_id=model_id,
            key_alias=key_slot.alias,
            project_id=key_slot.project_id,
            usage=data.get("usageMetadata", {}),
        )
