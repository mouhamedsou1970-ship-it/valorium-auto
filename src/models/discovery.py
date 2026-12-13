from __future__ import annotations
import os
from datetime import datetime, timezone
from typing import Dict, List
import yaml
from .base import BaseProviderAdapter, KeySlot, ModelCandidate, TaskType


DEFAULT_YAML_PATH = "config/models.yaml"


class ModelDiscovery:
    """Discovers available free models per enabled key and ranks them in config/models.yaml."""

    def __init__(self, adapters: Dict[str, BaseProviderAdapter], yaml_path: str = DEFAULT_YAML_PATH):
        self.adapters = adapters
        self.yaml_path = yaml_path

    def discover_provider(self, provider: str, key_slots: List[KeySlot]) -> List[ModelCandidate]:
        adapter = self.adapters.get(provider)
        if not adapter or not key_slots:
            return []
        collected: Dict[str, ModelCandidate] = {}
        for ks in key_slots:
            try:
                cands = adapter.list_models(ks)
                for c in cands:
                    if c.model_id not in collected:
                        collected[c.model_id] = c
                if collected:
                    break
            except Exception:
                continue
        return list(collected.values())

    def discover_all(self, slots_by_provider: Dict[str, List[KeySlot]]) -> Dict[str, List[Dict]]:
        all_candidates: List[ModelCandidate] = []
        for provider, key_slots in slots_by_provider.items():
            if provider in self.adapters and key_slots:
                all_candidates.extend(self.discover_provider(provider, key_slots))

        tasks_map: Dict[str, List[Dict]] = {t.value: [] for t in TaskType}
        for c in sorted(all_candidates, key=lambda x: (x.priority, x.provider, x.model_id)):
            entry = {
                "provider": c.provider,
                "model_id": c.model_id,
                "supports_vision": c.supports_vision,
                "supports_tts": c.supports_tts,
                "free_tier": c.free_tier,
                "priority": c.priority,
            }
            for t in c.tasks:
                if t in tasks_map:
                    tasks_map[t].append(entry)

        doc = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "enabled_providers": sorted(list(slots_by_provider.keys())),
            "tasks": tasks_map,
        }
        os.makedirs(os.path.dirname(self.yaml_path) or ".", exist_ok=True)
        with open(self.yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
        return tasks_map

    def load_or_discover(self, slots_by_provider: Dict[str, List[KeySlot]]) -> Dict[str, List[Dict]]:
        if os.path.exists(self.yaml_path):
            try:
                with open(self.yaml_path, "r", encoding="utf-8") as f:
                    doc = yaml.safe_load(f) or {}
                tasks = doc.get("tasks")
                if isinstance(tasks, dict) and any(tasks.values()):
                    return tasks
            except Exception:
                pass
        return self.discover_all(slots_by_provider)

    def refresh_provider(self, provider: str, slots_by_provider: Dict[str, List[KeySlot]]) -> Dict[str, List[Dict]]:
        """Re-discovers models for a provider (e.g. after 404) and updates models.yaml."""
        current = self.load_or_discover(slots_by_provider)
        fresh = self.discover_provider(provider, slots_by_provider.get(provider, []))
        for t in current:
            current[t] = [item for item in current[t] if item.get("provider") != provider]
        for c in sorted(fresh, key=lambda x: (x.priority, x.model_id)):
            entry = {
                "provider": c.provider,
                "model_id": c.model_id,
                "supports_vision": c.supports_vision,
                "supports_tts": c.supports_tts,
                "free_tier": c.free_tier,
                "priority": c.priority,
            }
            for t in c.tasks:
                if t in current:
                    current[t].append(entry)
                    current[t].sort(key=lambda x: (x.get("priority", 100), x.get("provider", ""), x.get("model_id", "")))

        doc = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "enabled_providers": sorted(list(slots_by_provider.keys())),
            "tasks": current,
        }
        with open(self.yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
        return current
