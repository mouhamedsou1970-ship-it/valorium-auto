from __future__ import annotations
from typing import List
from ..base import KeySlot, ModelCandidate, TaskType
from .openai_compat import OpenAICompatAdapter


class MistralAdapter(OpenAICompatAdapter):
    provider_name = "mistral"
    base_url = "https://api.mistral.ai/v1"

    def list_models(self, key_slot: KeySlot, timeout: int = 20) -> List[ModelCandidate]:
        items = self._raw_models(key_slot, timeout)
        out: List[ModelCandidate] = []
        seen = set()
        for m in items:
            mid = m.get("id", "")
            if mid in seen:
                continue
            seen.add(mid)
            low = mid.lower()
            if any(x in low for x in ["embed", "moderation", "ocr", "transcribe"]):
                continue
            caps = m.get("capabilities", {}) or {}
            is_vis = bool(caps.get("vision", False))
            tasks = [TaskType.SCRIPT.value, TaskType.DRAW_CODE.value, TaskType.ANALYTICS.value]
            if is_vis:
                tasks.append(TaskType.VISUAL_CRITIC.value)
            prio = 32 if "small" in low or "codestral" in low else 45
            out.append(ModelCandidate(
                provider="mistral",
                model_id=mid,
                tasks=tasks,
                supports_vision=is_vis,
                free_tier=True,
                priority=prio,
            ))
        return out
