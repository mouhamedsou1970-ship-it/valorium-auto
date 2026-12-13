from __future__ import annotations
from typing import List
from ..base import KeySlot, ModelCandidate, TaskType
from .openai_compat import OpenAICompatAdapter


class GroqAdapter(OpenAICompatAdapter):
    provider_name = "groq"
    base_url = "https://api.groq.com/openai/v1"

    def list_models(self, key_slot: KeySlot, timeout: int = 20) -> List[ModelCandidate]:
        items = self._raw_models(key_slot, timeout)
        out: List[ModelCandidate] = []
        for m in items:
            if not m.get("active", True):
                continue
            mid = m.get("id", "")
            low = mid.lower()
            # Exclude audio/guard/deprecated models from text/code routing
            if any(x in low for x in ["whisper", "orpheus", "guard", "safeguard", "llama-3.1-8b-instant"]):
                continue
            prio = 18 if "120b" in low else (22 if "qwen" in low else 28)
            out.append(ModelCandidate(
                provider="groq",
                model_id=mid,
                tasks=[TaskType.SCRIPT.value, TaskType.DRAW_CODE.value, TaskType.ANALYTICS.value],
                supports_vision=False,
                free_tier=True,
                priority=prio,
            ))
        return out
