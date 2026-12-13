from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class TaskType(str, Enum):
    SCRIPT = "script"
    DRAW_CODE = "draw_code"
    VISUAL_CRITIC = "visual_critic"
    TTS = "tts"
    ANALYTICS = "analytics"


@dataclass
class KeySlot:
    """Represents a single API key without ever exposing the raw secret in logs/state."""
    provider: str
    alias: str          # e.g. "GOOGLE_API_KEY_1"
    secret: str         # raw key kept in memory only
    project_id: str     # for Gemini project-level quota grouping; equals alias for others

    def masked(self) -> str:
        if len(self.secret) <= 10:
            return "***"
        return f"{self.secret[:6]}...{self.secret[-4:]}"


@dataclass
class ModelCandidate:
    provider: str
    model_id: str
    tasks: List[str] = field(default_factory=list)
    supports_vision: bool = False
    supports_tts: bool = False
    free_tier: bool = True
    priority: int = 100
    notes: str = ""


@dataclass
class ModelRequest:
    task: TaskType
    prompt: str
    system_prompt: str = ""
    images_b64: List[str] = field(default_factory=list)
    json_schema: Optional[Dict[str, Any]] = None
    code_validator: Optional[Callable[[str], None]] = None
    max_tokens: int = 2048
    temperature: float = 0.4
    timeout_sec: int = 25
    voice_name: str = "Kore"


@dataclass
class ModelResponse:
    text: str = ""
    audio_bytes: Optional[bytes] = None
    audio_mime: str = ""
    provider: str = ""
    model_id: str = ""
    key_alias: str = ""
    project_id: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)


class BaseProviderAdapter:
    provider_name: str = "base"

    def list_models(self, key_slot: KeySlot, timeout: int = 20) -> List[ModelCandidate]:
        raise NotImplementedError

    def generate(self, key_slot: KeySlot, model_id: str, request: ModelRequest) -> ModelResponse:
        raise NotImplementedError
