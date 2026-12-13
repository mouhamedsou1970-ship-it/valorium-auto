from __future__ import annotations
import json
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List
import requests
from ..models.base import ModelRequest, TaskType
from ..models.router import ModelRouter
from ..models.validators import validate_json_output

TOPIC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["topic_id", "title_ar", "news_hook_ar", "concept_ar", "source_url"],
    "properties": {
        "topic_id": {"type": "string", "minLength": 3},
        "title_ar": {"type": "string", "minLength": 5},
        "news_hook_ar": {"type": "string", "minLength": 10},
        "concept_ar": {"type": "string", "minLength": 10},
        "source_url": {"type": "string"},
    },
}

RSS_FEEDS = [
    "https://techcrunch.com/category/artificial-intelligence/feed/",
    "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
    "https://www.wired.com/feed/category/gear/latest/rss",
]


def load_history_ids(history_path: str = "state/history.json") -> set[str]:
    if not os.path.exists(history_path):
        return set()
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {item.get("topic_id", "") for item in data.get("published", []) if item.get("topic_id")}
    except Exception:
        return set()


def fetch_recent_ai_news(limit: int = 10) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    # 1. Hacker News Algolia API (free, no key)
    try:
        r = requests.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": "AI smartphone app robot car health privacy", "tags": "story", "hitsPerPage": 8},
            timeout=10,
        )
        if r.status_code == 200:
            for h in r.json().get("hits", []):
                title = (h.get("title") or "").strip()
                url = (h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}").strip()
                if title:
                    items.append({"title": title, "url": url, "source": "HackerNews"})
    except Exception:
        pass

    # 2. Free RSS feeds
    for feed_url in RSS_FEEDS:
        try:
            r = requests.get(feed_url, timeout=10, headers={"User-Agent": "ValoriumAuto/1.0"})
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                for entry in root.findall(".//item")[:5] + root.findall(".//{http://www.w3.org/2005/Atom}entry")[:5]:
                    t_el = entry.find("title") or entry.find("{http://www.w3.org/2005/Atom}title")
                    l_el = entry.find("link") or entry.find("{http://www.w3.org/2005/Atom}link")
                    title = (t_el.text or "").strip() if t_el is not None and t_el.text else ""
                    url = ""
                    if l_el is not None:
                        url = (l_el.text or l_el.attrib.get("href", "")).strip()
                    if title:
                        items.append({"title": title, "url": url, "source": "RSS"})
        except Exception:
            continue

    return items[:limit]


def select_topic(
    router: ModelRouter,
    history_path: str = "state/history.json",
    learnings_path: str = "state/learnings.json",
) -> Dict[str, Any]:
    used_ids = load_history_ids(history_path)
    news = fetch_recent_ai_news(limit=12)
    if not news:
        news = [
            {"title": "Mixture of Experts: Running 70B+ AI models with only 4B active parameters", "url": "https://allenai.org", "source": "Fallback"},
            {"title": "How AI Attention Mechanisms Resolve Word Ambiguity in Context", "url": "https://arxiv.org", "source": "Fallback"},
        ]

    learnings_hint = ""
    if os.path.exists(learnings_path):
        try:
            with open(learnings_path, "r", encoding="utf-8") as f:
                learnings_hint = f"\nPrevious performance insights: {f.read()[:600]}"
        except Exception:
            pass

    prompt = (
        "Pick ONE tech/AI news item below that makes the best 45-second Arabic educational Short for the GENERAL PUBLIC "
        "(everyday smartphone users, students, families — NOT developers or DevOps engineers).\n"
        "STRICT FILTER:\n"
        "- REJECT niche developer/infrastructure/coding topics (e.g., Kubernetes, Docker, CI/CD, APIs, quantization, compiler/kernel internals, enterprise servers).\n"
        "- PREFER relatable topics that affect daily life: smartphones, everyday apps, medicine/health, robots, smart cars, voice/camera features, online privacy/scams.\n"
        "- Explain the core idea in plain, everyday Arabic with ZERO unexplained technical jargon.\n"
        f"Already published topic_ids (DO NOT REPEAT): {sorted(list(used_ids))}\n"
        f"Candidate news:\n{json.dumps(news, ensure_ascii=False, indent=2)}\n"
        f"{learnings_hint}\n\n"
        "Return ONLY valid JSON with keys: topic_id (short English kebab-case slug), title_ar, news_hook_ar, concept_ar, source_url."
    )
    resp = router.call(ModelRequest(task=TaskType.SCRIPT, prompt=prompt, json_schema=TOPIC_SCHEMA, max_tokens=700))
    topic = validate_json_output(resp.text, TOPIC_SCHEMA)
    if topic["topic_id"] in used_ids:
        topic["topic_id"] = f"{topic['topic_id']}-v2"
    return topic
