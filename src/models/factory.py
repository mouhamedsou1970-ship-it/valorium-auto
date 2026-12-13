from __future__ import annotations
from typing import Dict
from .adapters.cohere_adapter import CohereAdapter
from .adapters.gemini_adapter import GeminiAdapter
from .adapters.groq_adapter import GroqAdapter
from .adapters.mistral_adapter import MistralAdapter
from .adapters.openrouter_adapter import OpenRouterAdapter
from .adapters.zai_adapter import ZaiAdapter
from .base import BaseProviderAdapter
from .discovery import ModelDiscovery
from .key_loader import load_key_slots_from_env
from .router import ModelRouter
from .state_store import StateStore
from ..notify.telegram import TelegramNotifier


def build_adapters() -> Dict[str, BaseProviderAdapter]:
    return {
        "gemini": GeminiAdapter(),
        "groq": GroqAdapter(),
        "zai": ZaiAdapter(),
        "openrouter": OpenRouterAdapter(),
        "cohere": CohereAdapter(),
        "mistral": MistralAdapter(),
    }


def build_router(
    state_path: str = "state/model_state.json",
    models_yaml_path: str = "config/models.yaml",
) -> ModelRouter:
    slots = load_key_slots_from_env()
    adapters = {k: v for k, v in build_adapters().items() if k in slots}
    store = StateStore(state_path)
    discovery = ModelDiscovery(adapters, yaml_path=models_yaml_path)
    notifier = TelegramNotifier()
    return ModelRouter(
        adapters=adapters,
        slots_by_provider=slots,
        store=store,
        discovery=discovery,
        notifier=notifier,
    )
