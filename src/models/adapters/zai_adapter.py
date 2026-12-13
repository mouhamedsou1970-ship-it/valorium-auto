from __future__ import annotations
from typing import List
from ..base import KeySlot, ModelCandidate, TaskType
from .openai_compat import OpenAICompatAdapter


class ZaiAdapter(OpenAICompatAdapter):
    provider_name = "zai"
    base_url = "https://api.z.ai/api/paas/v4"

    def list_models(self, key_slot: KeySlot, timeout: int = 20) -> List[ModelCandidate]:
        items = self._raw_models(key_slot, timeout)
        out: List[ModelCandidate] = []
        for m in items:
            mid = m.get("id", "")
            low = mid.lower()
            # Only free Flash models on Z.AI free tier (exclude paid FlashX and non-flash)
            if "flash" not in low or "flashx" in low:
                continue
            is_vis = "v-flash" in low
            tasks = [TaskType.VISUAL_CRITIC.value] if is_vis else [TaskType.SCRIPT.value, TaskType.DRAW_CODE.value, TaskType.ANALYTICS.value]
            prio = 20 if "4.7" in low else (24 if is_vis else 30)
            out.append(ModelCandidate(
                provider="zai",
                model_id=mid,
                tasks=tasks,
                supports_vision=is_vis,
                free_tier=True,
                priority=prio,
            ))
        return out
