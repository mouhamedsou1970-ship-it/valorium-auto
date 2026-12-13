from __future__ import annotations
import json
import os
from typing import Dict, List
from .base import KeySlot


def load_key_slots_from_env() -> Dict[str, List[KeySlot]]:
    """
    Loads API keys strictly from environment variables (GitHub Secrets).
    Deduplicates identical secrets and groups Gemini keys by project_id.
    Only providers with at least one key are returned.
    """
    slots: Dict[str, List[KeySlot]] = {}
    seen_secrets = set()

    def add_slot(provider: str, alias: str, secret: str, project_id: str = "") -> None:
        secret = (secret or "").strip()
        if not secret or secret in seen_secrets:
            return
        seen_secrets.add(secret)
        pid = (project_id or alias).strip()
        slots.setdefault(provider, []).append(
            KeySlot(provider=provider, alias=alias, secret=secret, project_id=pid)
        )

    # 1. Gemini: optional JSON list [{"key": "...", "project_id": "..."}] or numbered env vars
    g_json = os.getenv("GOOGLE_API_KEYS_JSON", "").strip()
    if g_json:
        try:
            items = json.loads(g_json)
            for idx, item in enumerate(items, 1):
                if isinstance(item, dict) and item.get("key"):
                    add_slot("gemini", f"GOOGLE_JSON_{idx}", item["key"], item.get("project_id", f"proj_{idx}"))
        except Exception:
            pass

    if os.getenv("GOOGLE_API_KEY"):
        add_slot("gemini", "GOOGLE_API_KEY", os.getenv("GOOGLE_API_KEY", ""), os.getenv("GOOGLE_PROJECT_ID", "proj_main"))

    for i in range(1, 11):
        val = os.getenv(f"GOOGLE_API_KEY_{i}", "")
        if val:
            proj = os.getenv(f"GOOGLE_PROJECT_{i}", f"proj_google_{i}")
            add_slot("gemini", f"GOOGLE_API_KEY_{i}", val, proj)

    # 2. Groq (supports multiple keys)
    if os.getenv("GROQ_API_KEY"):
        add_slot("groq", "GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
    for i in range(1, 6):
        val = os.getenv(f"GROQ_API_KEY_{i}", "")
        if val:
            add_slot("groq", f"GROQ_API_KEY_{i}", val)

    # 3. Single-key providers
    for env_name, prov in [
        ("ZAI_API_KEY", "zai"),
        ("OPENROUTER_API_KEY", "openrouter"),
        ("COHERE_API_KEY", "cohere"),
        ("MISTRAL_API_KEY", "mistral"),
    ]:
        val = os.getenv(env_name, "")
        if val:
            add_slot(prov, env_name, val)

    return slots
