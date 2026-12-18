from __future__ import annotations
import argparse
import json
import os
import tempfile
import time
from typing import Any, Dict, List, Optional
import requests


class SocialPublisher:
    """
    Publishes vertical 9:16 Reels to Instagram (via Meta rupload binary upload)
    and Facebook Pages (via 3-step Graph API Reels binary upload).
    Supports retry on transient 5xx errors, platform error isolation,
    Facebook scheduled publishing, and staged deferred publishing for Instagram.
    """

    GRAPH_BASE = "https://graph.facebook.com/v21.0"
    RUPLOAD_IG = "https://rupload.facebook.com/ig-api-upload/v21.0"
    STAGED_RELEASE_TAG = "pending-ig-reel"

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

    @staticmethod
    def _request_with_retry(method: str, url: str, retries: int = 3, backoff: float = 5.0, **kwargs) -> requests.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                resp = requests.request(method, url, **kwargs)
                if resp.status_code >= 500 and attempt < retries - 1:
                    time.sleep(backoff * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as e:
                last_exc = e
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status is not None and status < 500:
                    raise
                if attempt < retries - 1:
                    time.sleep(backoff * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _publish_instagram_via_url(self, video_url: str, caption: str) -> Dict[str, Any]:
        """Publishes an Instagram Reel from a public HTTPS video_url and polls until FINISHED."""
        if not (self.ig_token and self.ig_user_id):
            raise RuntimeError("Instagram secrets are not configured")
        c = self._request_with_retry(
            "POST",
            f"{self.GRAPH_BASE}/{self.ig_user_id}/media",
            data={
                "media_type": "REELS",
                "video_url": video_url,
                "caption": caption[:2100],
                "share_to_feed": "true",
                "access_token": self.ig_token,
            },
            timeout=45,
        )
        creation_id = c.json()["id"]

        for _ in range(30):
            time.sleep(5)
            st = requests.get(
                f"{self.GRAPH_BASE}/{creation_id}",
                params={"fields": "status_code,status", "access_token": self.ig_token},
                timeout=20,
            ).json()
            code = st.get("status_code")
            if code == "FINISHED":
                break
            if code == "ERROR":
                raise RuntimeError(f"Instagram container processing failed: {st}")
        else:
            raise TimeoutError("Timed out waiting for Instagram container processing.")

        pub = self._request_with_retry(
            "POST",
            f"{self.GRAPH_BASE}/{self.ig_user_id}/media_publish",
            data={"creation_id": creation_id, "access_token": self.ig_token},
            timeout=45,
        )
        return {"platform": "instagram", "status": "published", "media_id": pub.json().get("id", "")}

    def publish_instagram_reel_file(self, video_path: str, caption: str) -> Dict[str, Any]:
        if not (self.ig_token and self.ig_user_id):
            raise RuntimeError("Instagram secrets are not configured")
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        # If running on GitHub Actions, host temporarily on GitHub Release and use video_url
        if os.environ.get("GITHUB_TOKEN") and os.environ.get("GITHUB_REPOSITORY"):
            self.stage_instagram_reel(video_path, caption)
            return self.publish_staged_instagram_reel()

        # Fallback: direct rupload binary upload
        c = self._request_with_retry(
            "POST",
            f"{self.GRAPH_BASE}/{self.ig_user_id}/media",
            data={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": caption[:2100],
                "access_token": self.ig_token,
            },
            timeout=30,
        )
        creation_id = c.json()["id"]

        file_size = os.path.getsize(video_path)
        with open(video_path, "rb") as f:
            video_bytes = f.read()
        self._request_with_retry(
            "POST",
            f"{self.RUPLOAD_IG}/{creation_id}",
            headers={
                "Authorization": f"OAuth {self.ig_token}",
                "offset": "0",
                "file_size": str(file_size),
                "Content-Type": "application/octet-stream",
            },
            data=video_bytes,
            timeout=300,
        )

        pub = self._request_with_retry(
            "POST",
            f"{self.GRAPH_BASE}/{self.ig_user_id}/media_publish",
            data={"creation_id": creation_id, "access_token": self.ig_token},
            timeout=30,
        )
        return {"platform": "instagram", "status": "published", "media_id": pub.json().get("id", "")}

    def publish_facebook_reel_file(
        self,
        video_path: str,
        description: str,
        scheduled_publish_time: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not (self.fb_token and self.fb_page_id):
            raise RuntimeError("Facebook Page secrets are not configured")
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Step 1: Initialize upload session
        init = self._request_with_retry(
            "POST",
            f"{self.GRAPH_BASE}/{self.fb_page_id}/video_reels",
            data={"upload_phase": "start", "access_token": self.fb_token},
            timeout=30,
        )
        init_json = init.json()
        video_id = init_json["video_id"]
        upload_url = init_json["upload_url"]

        # Step 2: Upload binary MP4
        file_size = os.path.getsize(video_path)
        with open(video_path, "rb") as f:
            video_bytes = f.read()
        self._request_with_retry(
            "POST",
            upload_url,
            headers={
                "Authorization": f"OAuth {self.fb_token}",
                "offset": "0",
                "file_size": str(file_size),
                "Content-Type": "application/octet-stream",
            },
            data=video_bytes,
            timeout=300,
        )

        # Step 3: Finish & publish (or schedule if >= 10 minutes in future)
        finish_data: Dict[str, Any] = {
            "upload_phase": "finish",
            "video_id": video_id,
            "description": description[:2100],
            "access_token": self.fb_token,
        }
        is_scheduled = bool(scheduled_publish_time and scheduled_publish_time > int(time.time()) + 600)
        if is_scheduled:
            finish_data["video_state"] = "SCHEDULED"
            finish_data["scheduled_publish_time"] = str(scheduled_publish_time)
        else:
            finish_data["video_state"] = "PUBLISHED"

        fin = self._request_with_retry(
            "POST",
            f"{self.GRAPH_BASE}/{self.fb_page_id}/video_reels",
            data=finish_data,
            timeout=30,
        )
        return {
            "platform": "facebook",
            "status": "scheduled" if is_scheduled else "published",
            "video_id": video_id,
            "result": fin.json(),
        }

    def stage_instagram_reel(self, video_path: str, caption: str) -> Dict[str, Any]:
        """Uploads rendered MP4 + caption.json to GitHub Release `pending-ig-reel` for timed publishing."""
        gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
        repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
        if not (gh_tok and repo):
            raise RuntimeError("GITHUB_TOKEN and GITHUB_REPOSITORY are required to stage Instagram Reel")
        hdrs = {"Authorization": f"Bearer {gh_tok}", "Accept": "application/vnd.github+json"}
        rel_url = f"https://api.github.com/repos/{repo}/releases/tags/{self.STAGED_RELEASE_TAG}"
        r = requests.get(rel_url, headers=hdrs, timeout=20)
        if r.status_code == 404:
            r = requests.post(
                f"https://api.github.com/repos/{repo}/releases",
                headers=hdrs,
                json={"tag_name": self.STAGED_RELEASE_TAG, "name": "Pending Instagram Reel", "prerelease": True},
                timeout=20,
            )
        r.raise_for_status()
        rel = r.json()
        # Clean up any previous pending assets
        for asset in rel.get("assets", []):
            if asset.get("name") in ("pending_reel.mp4", "pending_caption.json"):
                requests.delete(asset["url"], headers=hdrs, timeout=20)

        up_base = rel["upload_url"].split("{")[0]
        with open(video_path, "rb") as vf:
            requests.post(
                f"{up_base}?name=pending_reel.mp4",
                headers={**hdrs, "Content-Type": "video/mp4"},
                data=vf.read(),
                timeout=180,
            ).raise_for_status()
        requests.post(
            f"{up_base}?name=pending_caption.json",
            headers={**hdrs, "Content-Type": "application/json"},
            data=json.dumps({"caption": caption}, ensure_ascii=False).encode("utf-8"),
            timeout=30,
        ).raise_for_status()
        return {"platform": "instagram", "status": "staged"}

    def publish_staged_instagram_reel(self) -> Dict[str, Any]:
        """Publishes pending MP4 from GitHub Release using its public HTTPS video_url, then cleans up."""
        gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
        repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
        if not (gh_tok and repo):
            raise RuntimeError("GITHUB_TOKEN and GITHUB_REPOSITORY are required")
        hdrs = {"Authorization": f"Bearer {gh_tok}", "Accept": "application/vnd.github+json"}
        r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{self.STAGED_RELEASE_TAG}", headers=hdrs, timeout=20)
        if r.status_code == 404:
            return {"platform": "instagram", "status": "no_pending_reel"}
        r.raise_for_status()
        assets = {a["name"]: a for a in r.json().get("assets", [])}
        if "pending_reel.mp4" not in assets or "pending_caption.json" not in assets:
            return {"platform": "instagram", "status": "no_pending_reel"}

        dl_hdrs = {"Authorization": f"Bearer {gh_tok}", "Accept": "application/octet-stream"}
        cap_raw = requests.get(assets["pending_caption.json"]["url"], headers=dl_hdrs, timeout=30)
        cap_raw.raise_for_status()
        caption = cap_raw.json().get("caption", "")

        video_url = assets["pending_reel.mp4"]["browser_download_url"]
        res = self._publish_instagram_via_url(video_url, caption)

        for name in ("pending_reel.mp4", "pending_caption.json"):
            requests.delete(assets[name]["url"], headers=hdrs, timeout=20)
        return res

    def publish_all_available(
        self,
        video_path: str,
        caption: str,
        fb_scheduled_time: Optional[int] = None,
        defer_instagram: bool = False,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        avail = self.available_platforms()
        if "instagram" in avail:
            try:
                if defer_instagram:
                    results.append(self.stage_instagram_reel(video_path, caption))
                else:
                    results.append(self.publish_instagram_reel_file(video_path, caption))
            except Exception as e:
                results.append({"platform": "instagram", "status": "error", "error": str(e)[:250]})
        if "facebook" in avail:
            try:
                results.append(
                    self.publish_facebook_reel_file(
                        video_path, caption, scheduled_publish_time=fb_scheduled_time
                    )
                )
            except Exception as e:
                results.append({"platform": "facebook", "status": "error", "error": str(e)[:250]})
        return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish-staged-ig", action="store_true")
    args = ap.parse_args()
    if args.publish_staged_ig:
        from ..notify.telegram import TelegramNotifier
        notifier = TelegramNotifier()
        try:
            out = SocialPublisher().publish_staged_instagram_reel()
            print(json.dumps(out, ensure_ascii=False))
            if out.get("status") == "published":
                notifier.send(f"📸 تم نشر الريلز المجدول على إنستغرام بنجاح! (media_id: {out.get('media_id', '')})")
        except Exception as exc:
            notifier.send(f"❌ تعذر نشر الريلز المجدول على إنستغرام: {type(exc).__name__}: {str(exc)[:250]}")
            raise
