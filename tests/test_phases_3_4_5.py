import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from src.analytics.learner import run_weekly_learning
from src.models.base import ModelResponse
from src.pipeline.visual_critic import review_and_repair_scenes
from src.publish.social import SocialPublisher
from src.publish.youtube import YouTubePublisher
from src.state.topic_history import TopicHistory


class TestPhases345(unittest.TestCase):
    def test_visual_critic_repairs_low_score(self):
        mock_router = MagicMock()
        # 1st call: critic rejects (score 4); 2nd call: scene_drawer regenerates code; 3rd call: critic approves (score 9)
        mock_router.call.side_effect = [
            ModelResponse(text=json.dumps({
                "approved": False,
                "score": 4,
                "issues": ["Too small"],
                "fix_instruction": "Make circles larger",
            })),
            ModelResponse(text="def draw_scene(d, p_build, t_local):\n    d.ellipse([400, 1000, 680, 1400], outline=(255,255,255), width=7)\n"),
            ModelResponse(text=json.dumps({
                "approved": True,
                "score": 9,
                "issues": [],
                "fix_instruction": "",
            })),
        ]
        timings = {
            "shots": [
                {"start": 0.0, "end": 3.0, "text": "الذكاء الاصطناعي يتعلم", "keyword": "يتعلم", "visual_idea": "neural circle"}
            ]
        }
        initial_code = ["def draw_scene(d, p_build, t_local):\n    d.ellipse([520, 1200, 560, 1240], outline=(255,255,255), width=5)\n"]
        res = review_and_repair_scenes(mock_router, timings, initial_code, min_score=7, max_repairs_per_shot=1)
        self.assertEqual(res["repaired_count"], 1)
        self.assertEqual(res["reports"][0]["score"], 9)
        self.assertTrue(res["reports"][0]["approved"])

    def test_topic_history_prevents_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "published_topics.json")
            h = TopicHistory(p)
            self.assertFalse(h.is_duplicate("كيف تتعلم النماذج؟", "https://example.com/a"))
            h.record("كيف تتعلم النماذج؟", "https://example.com/a", run_id="r1", video_id="v1")
            self.assertTrue(h.is_duplicate("كيف تتعلم النماذج", "https://example.com/b"))
            self.assertTrue(h.is_duplicate("عنوان مختلف", "https://example.com/a"))

    def test_youtube_publisher_resumable_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "video.mp4")
            with open(vid, "wb") as f:
                f.write(b"\x00\x00\x00\x18ftypmp42")
            hist = os.path.join(tmp, "published_videos.json")
            pub = YouTubePublisher("cid", "csec", "rtok", history_path=hist)
            self.assertTrue(pub.is_configured())

            with patch("src.publish.youtube.requests.post") as mock_post, patch("src.publish.youtube.requests.put") as mock_put:
                tok_resp = MagicMock()
                tok_resp.json.return_value = {"access_token": "tok123"}
                init_resp = MagicMock()
                init_resp.headers = {"Location": "https://upload.example.com/session1"}
                mock_post.side_effect = [tok_resp, init_resp]

                up_resp = MagicMock()
                up_resp.json.return_value = {"id": "yt_abc123"}
                mock_put.return_value = up_resp

                rec = pub.upload(vid, "عنوان تجريبي", "وصف تجريبي")
                self.assertEqual(rec["video_id"], "yt_abc123")
                self.assertIn("/shorts/yt_abc123", rec["url"])
                self.assertTrue(os.path.exists(hist))

    def test_social_publisher_optional_platforms(self):
        with patch.dict(os.environ, {"IG_ACCESS_TOKEN": "ig", "IG_USER_ID": "123"}, clear=True):
            sp = SocialPublisher()
            self.assertEqual(sp.available_platforms(), ["instagram"])

    def test_weekly_learning_updates_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            vids = os.path.join(tmp, "published_videos.json")
            prof = os.path.join(tmp, "learnings.json")
            with open(vids, "w", encoding="utf-8") as f:
                json.dump({"videos": [{"platform": "youtube", "video_id": "v1"}]}, f)

            mock_router = MagicMock()
            mock_router.slots_by_provider = {}
            mock_router.call.return_value = ModelResponse(text=json.dumps({
                "winning_patterns": ["أسئلة الخطاف القصيرة"],
                "avoid_patterns": ["المقدمات الطويلة"],
                "recommended_angles": ["مقارنة النماذج"],
                "summary_ar": "الأسئلة القصيرة حققت أعلى احتفاظ بالمشاهدين.",
            }))

            with patch("src.analytics.learner.fetch_youtube_video_stats", return_value=[{"video_id": "v1", "views": 1500}]), \
                 patch("src.analytics.learner.TelegramNotifier.send"):
                out = run_weekly_learning(videos_path=vids, profile_path=prof, router=mock_router)
                self.assertTrue(os.path.exists(prof))
                self.assertIn("winning_patterns", out)


if __name__ == "__main__":
    unittest.main()
