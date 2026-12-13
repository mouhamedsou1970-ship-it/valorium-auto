from __future__ import annotations
from typing import List
from ..base import KeySlot, ModelCandidate, TaskType
from .openai_compat import OpenAICompatAdapter


class OpenRouterAdapter(OpenAICompatAdapter):
    provider_name = "openrouter"
    base_url = "https://openrouter.ai/api/v1"
    extra_headers = {"X-Title": "Valorium-Auto"}

    def list_models(self, key_slot: KeySlot, timeout: int = 20) -> List[ModelCandidate]:
        items = self._raw_models(key_slot, timeout)
        out: List[ModelCandidate] = []
        for m in items:
            mid = m.get("id", "")
            # Only use :free models
            if not mid.endswith(":free"):
                continue
            arch = m.get("architecture", {}) or {}
            in_mods = arch.get("input_modalities") or []
            is_vis = "image" in in_mods
            tasks = [TaskType.SCRIPT.value, TaskType.DRAW_CODE.value, TaskType.ANALYTICS.value]
            if is_vis:
                tasks.append(TaskType.VISUAL_CRITIC.value)
            out.append(ModelCandidate(
                provider="openrouter",
                model_id=mid,
                tasks=tasks,
                supports_vision=is_vis,
                free_tier=True,
                priority=40,
            ))
        return out
