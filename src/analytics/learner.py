from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List
import requests
from ..models.base import ModelRequest, TaskType
from ..models.factory import build_router
from ..models.validators import validate_json_output
from ..notify.telegram import TelegramNotifier

LEARNING_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["winning_patterns", "avoid_patterns", "recommended_angles", "summary_ar"],
    "properties": {
        "winning_patterns": {"type": "array", "items": {"type": "string"}},
        "avoid_patterns": {"type": "array", "items": {"type": "string"}},
        "recommended_angles": {"type": "array", "items": {"type": "string"}},
        "summary_ar": {"type": "string"},
    },
}


def fetch_youtube_video_stats(video_ids: List[str], api_key: str) -> List[Dict[str, Any]]:
    if not video_ids or not api_key:
        return []
    r = requests.get(
        "https://www.googleapis.com/youtube/v3/videos",
        params={"part": "snippet,statistics", "id": ",".join(video_ids[:50]), "key": api_key},
        timeout=20,
    )
    r.raise_for_status()
    out: List[Dict[str, Any]] = []
    for item in r.json().get("items", []):
        st = item.get("statistics", {})
        sn = item.get("snippet", {})
        out.append({
            "video_id": item.get("id", ""),
            "title": sn.get("title", ""),
            "views": int(st.get("viewCount", 0)),
            "likes": int(st.get("likeCount", 0)),
            "comments": int(st.get("commentCount", 0)),
        })
    return out


def run_weekly_learning(
    videos_path: str = "state/published_videos.json",
    profile_path: str = "state/learnings.json",
    router=None,
) -> Dict[str, Any]:
    """Phase 5: Fetches recent YouTube video metrics and updates prompt guidance."""
    if not os.path.exists(videos_path):
        return {"status": "no_videos_yet"}

    with open(videos_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    videos = raw.get("videos", []) if isinstance(raw, dict) else raw
    yt_ids = [v["video_id"] for v in videos if v.get("platform") == "youtube" and v.get("video_id")]
    if not yt_ids:
        return {"status": "no_youtube_ids"}

    router = router or build_router()
    gemini_slots = router.slots_by_provider.get("gemini", [])
    api_key = os.environ.get("YOUTUBE_API_KEY", "") or (gemini_slots[0].secret if gemini_slots else "")
    stats = fetch_youtube_video_stats(yt_ids[-20:], api_key) if api_key else []

    prompt = (
        "Analyze these recent Arabic AI Shorts performance metrics and extract actionable rules "
        "for future topic selection and script hooks:\n"
        f"{json.dumps(stats, ensure_ascii=False)}\n\n"
        "Return JSON with winning_patterns, avoid_patterns, recommended_angles, summary_ar."
    )
    resp = router.call(ModelRequest(task=TaskType.ANALYTICS, prompt=prompt, json_schema=LEARNING_SCHEMA))
    profile = validate_json_output(resp.text, LEARNING_SCHEMA)
    profile["updated_at"] = datetime.now(timezone.utc).isoformat()
    profile["sample_size"] = len(stats)

    os.makedirs(os.path.dirname(profile_path) or ".", exist_ok=True)
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)

    TelegramNotifier().send(f"📊 تقرير التعلم الأسبوعي لـ Valorium:\n{profile['summary_ar']}")
    return profile


if __name__ == "__main__":
    print(json.dumps(run_weekly_learning(), indent=2, ensure_ascii=False))
