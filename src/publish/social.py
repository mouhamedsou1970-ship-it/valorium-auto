from __future__ import annotations
import os
from typing import Any, Dict, List
import requests


class SocialPublisher:
    """
    Publishes vertical 9:16 Reels to Instagram (via Meta rupload binary upload)
    and Facebook Pages (via 3-step Graph API Reels binary upload).
    Activates only for platforms whose secrets are configured.
    """

    GRAPH_BASE = "https://graph.facebook.com/v21.0"
    RUPLOAD_IG = "https://rupload.facebook.com/ig-api-upload/v21.0"

    def __init__(self):
        self.ig_token = os.environ.get("IG_ACCESS_TOKEN", "").strip()
        self.ig_user_id = os.environ.get("IG_USER_ID", "").strip()
        self.fb_token = os.environ.get("FB_PAGE_TOKEN", "").strip()
        self.fb_page_id = os.environ.get("FB_PAGE_ID", "").strip()

    def available_platforms(self) -> List[str]:
        out: List[str] = []
        if self.ig_token and self.ig_user_id:
            out.append("instagram")
        if self.fb_token and self.fb_page_id:
            out.append("facebook")
        return out

    def publish_instagram_reel_file(self, video_path: str, caption: str) -> Dict[str, Any]:
        if not (self.ig_token and self.ig_user_id):
            raise RuntimeError("Instagram secrets are not configured")
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Step 1: Create resumable upload container
        c = requests.post(
            f"{self.GRAPH_BASE}/{self.ig_user_id}/media",
            data={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": caption[:2100],
                "access_token": self.ig_token,
            },
            timeout=30,
        )
        c.raise_for_status()
        creation_id = c.json()["id"]

        # Step 2: Upload binary MP4 to Meta rupload endpoint
        file_size = os.path.getsize(video_path)
        with open(video_path, "rb") as f:
            up = requests.post(
                f"{self.RUPLOAD_IG}/{creation_id}",
                headers={
                    "Authorization": f"OAuth {self.ig_token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Type": "application/octet-stream",
                },
                data=f,
                timeout=300,
            )
        up.raise_for_status()

        # Step 3: Publish container
        pub = requests.post(
            f"{self.GRAPH_BASE}/{self.ig_user_id}/media_publish",
            data={"creation_id": creation_id, "access_token": self.ig_token},
            timeout=30,
        )
        pub.raise_for_status()
        return {"platform": "instagram", "media_id": pub.json().get("id", "")}

    def publish_facebook_reel_file(self, video_path: str, description: str) -> Dict[str, Any]:
        if not (self.fb_token and self.fb_page_id):
            raise RuntimeError("Facebook Page secrets are not configured")
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Step 1: Initialize upload session
        init = requests.post(
            f"{self.GRAPH_BASE}/{self.fb_page_id}/video_reels",
            data={"upload_phase": "start", "access_token": self.fb_token},
            timeout=30,
        )
        init.raise_for_status()
        init_json = init.json()
        video_id = init_json["video_id"]
        upload_url = init_json["upload_url"]

        # Step 2: Upload binary MP4
        file_size = os.path.getsize(video_path)
        with open(video_path, "rb") as f:
            up = requests.post(
                upload_url,
                headers={
                    "Authorization": f"OAuth {self.fb_token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Type": "application/octet-stream",
                },
                data=f,
                timeout=300,
            )
        up.raise_for_status()

        # Step 3: Finish & publish Reel
        fin = requests.post(
            f"{self.GRAPH_BASE}/{self.fb_page_id}/video_reels",
            data={
                "upload_phase": "finish",
                "video_id": video_id,
                "video_state": "PUBLISHED",
                "description": description[:2100],
                "access_token": self.fb_token,
            },
            timeout=30,
        )
        fin.raise_for_status()
        return {"platform": "facebook", "video_id": video_id, "result": fin.json()}

    def publish_all_available(self, video_path: str, caption: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if "instagram" in self.available_platforms():
            results.append(self.publish_instagram_reel_file(video_path, caption))
        if "facebook" in self.available_platforms():
            results.append(self.publish_facebook_reel_file(video_path, caption))
        return results
