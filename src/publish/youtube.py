from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import requests


class YouTubePublisher:
    """Uploads rendered MP4 videos to YouTube via Data API v3 using OAuth2 refresh token."""

    TOKEN_URL = "https://oauth2.googleapis.com/token"
    UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        refresh_token: Optional[str] = None,
        history_path: str = "state/published_videos.json",
    ):
        self.client_id = client_id if client_id is not None else os.environ.get("YOUTUBE_CLIENT_ID", "")
        self.client_secret = client_secret if client_secret is not None else os.environ.get("YOUTUBE_CLIENT_SECRET", "")
        self.refresh_token = refresh_token if refresh_token is not None else os.environ.get("YOUTUBE_REFRESH_TOKEN", "")
        self.history_path = history_path

    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.refresh_token)

    def _get_access_token(self) -> str:
        r = requests.post(
            self.TOKEN_URL,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": self.refresh_token,
                "grant_type": "refresh_token",
            },
            timeout=20,
        )
        r.raise_for_status()
        return r.json()["access_token"]

    def upload(
        self,
        video_path: str,
        title: str,
        description: str,
        tags: Optional[list[str]] = None,
        privacy_status: str = "public",
        is_short: bool = True,
        publish_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.is_configured():
            raise RuntimeError("YouTube OAuth secrets are not configured")
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        token = self._get_access_token()
        final_title = title[:95]
        if is_short and "#Shorts" not in description:
            description = f"{description.strip()}\n\n#Shorts #AI #الذكاء_الاصطناعي"

        status_obj: Dict[str, Any] = {
            "privacyStatus": "private" if publish_at else privacy_status,
            "selfDeclaredMadeForKids": False,
        }
        if publish_at:
            status_obj["publishAt"] = publish_at

        metadata = {
            "snippet": {
                "title": final_title,
                "description": description[:4900],
                "tags": tags or ["AI", "الذكاء الاصطناعي", "Shorts", "Valorium"],
                "categoryId": "28",  # Science & Technology
                "defaultLanguage": "ar",
            },
            "status": status_obj,
        }

        # Resumable upload initiation
        init_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "video/mp4",
            "X-Upload-Content-Length": str(os.path.getsize(video_path)),
        }
        init_resp = requests.post(
            f"{self.UPLOAD_URL}?uploadType=resumable&part=snippet,status",
            headers=init_headers,
            json=metadata,
            timeout=30,
        )
        init_resp.raise_for_status()
        upload_url = init_resp.headers["Location"]

        with open(video_path, "rb") as f:
            up_resp = requests.put(
                upload_url,
                headers={"Content-Type": "video/mp4"},
                data=f,
                timeout=300,
            )
        up_resp.raise_for_status()
        result = up_resp.json()
        video_id = result.get("id", "")
        record = {
            "platform": "youtube",
            "video_id": video_id,
            "url": f"https://www.youtube.com/shorts/{video_id}" if is_short else f"https://www.youtube.com/watch?v={video_id}",
            "title": final_title,
            "privacy_status": privacy_status,
            "published_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save_history(record)
        return record

    def _save_history(self, record: Dict[str, Any]) -> None:
        items = []
        if os.path.exists(self.history_path):
            with open(self.history_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                items = data if isinstance(data, list) else data.get("videos", [])
        items.append(record)
        os.makedirs(os.path.dirname(self.history_path) or ".", exist_ok=True)
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump({"videos": items}, f, indent=2, ensure_ascii=False)
