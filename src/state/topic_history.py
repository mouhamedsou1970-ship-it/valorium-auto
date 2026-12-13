from __future__ import annotations
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List


def _normalize(text: str) -> str:
    cleaned = re.sub(r"[؟،؛.!?:\"'«»\-_/\\()\[\]]+", " ", text.lower())
    cleaned = re.sub(r"[^\w\u0600-\u06FF\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class TopicHistory:
    """Prevents duplicate news/concept episodes across runs."""

    def __init__(self, path: str = "state/published_topics.json"):
        self.path = path
        self.items: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.items = data if isinstance(data, list) else data.get("topics", [])
        else:
            self.items = []

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"topics": self.items}, f, indent=2, ensure_ascii=False)

    def _fingerprint(self, title: str, url: str = "") -> str:
        base = f"{_normalize(title)}|{url.strip().lower()}"
        return hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]

    def is_duplicate(self, title: str, url: str = "") -> bool:
        norm = _normalize(title)
        fp = self._fingerprint(title, url)
        for it in self.items:
            if it.get("fingerprint") == fp:
                return True
            if url and it.get("url") and it["url"].strip().lower() == url.strip().lower():
                return True
            if norm and it.get("norm_title") == norm:
                return True
        return False

    def record(self, title: str, url: str = "", run_id: str = "", video_id: str = "") -> None:
        if self.is_duplicate(title, url):
            return
        self.items.append({
            "fingerprint": self._fingerprint(title, url),
            "norm_title": _normalize(title),
            "title": title,
            "url": url,
            "run_id": run_id,
            "video_id": video_id,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        })
        self.save()
