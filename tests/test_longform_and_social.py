import json
import os
import tempfile
import unittest
import wave
from datetime import datetime
from unittest.mock import MagicMock, patch

from src.pipeline.longform import advance_weekly_longform, render_longform_chapter
from src.pipeline.runner import ALGERIA_TZ, run_pipeline
from src.publish.social import SocialPublisher


def _make_silent_wav(path: str, duration_sec: float = 1.0, rate: int = 24000) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * duration_sec))


class TestLongformAndSocial(unittest.TestCase):
    def test_instagram_and_facebook_binary_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = os.path.join(tmp, "reel.mp4")
            with open(mp4, "wb") as f:
                f.write(b"\x00\x00\x00\x18ftypmp42")

            with patch.dict(os.environ, {
                "IG_ACCESS_TOKEN": "ig_tok",
                "IG_USER_ID": "ig_123",
                "FB_PAGE_TOKEN": "fb_tok",
                "FB_PAGE_ID": "fb_456",
            }, clear=True):
                sp = SocialPublisher()
                self.assertEqual(sp.available_platforms(), ["instagram", "facebook"])

                with patch("src.publish.social.requests.post") as mock_post:
                    ig_c = MagicMock(); ig_c.json.return_value = {"id": "cr_1"}
                    ig_u = MagicMock()
                    ig_p = MagicMock(); ig_p.json.return_value = {"id": "ig_media_1"}
                    fb_i = MagicMock(); fb_i.json.return_value = {"video_id": "fb_v1", "upload_url": "https://rupload.fb/1"}
                    fb_u = MagicMock()
                    fb_f = MagicMock(); fb_f.json.return_value = {"success": True}
                    mock_post.side_effect = [ig_c, ig_u, ig_p, fb_i, fb_u, fb_f]

                    res = sp.publish_all_available(mp4, "كابشن تجريبي")
                    self.assertEqual(len(res), 2)
                    self.assertEqual(res[0]["platform"], "instagram")
                    self.assertEqual(res[1]["platform"], "facebook")

    def test_render_longform_chapter_1080p(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "ch1.wav")
            _make_silent_wav(wav, 0.8)
            out = os.path.join(tmp, "ch1.mp4")
            timings = {
                "total_dur": 0.8,
                "shots": [{
                    "start": 0.0,
                    "end": 0.8,
                    "text": "الذكاء الاصطناعي يتطور بسرعة",
                    "keyword": "الذكاء",
                    "visual_idea": "glowing node",
                }],
            }
            codes = ["def draw_scene(d, p_build, t_local):\n    d.ellipse([440, 1110, 640, 1310], outline=(255,255,255), width=6)\n"]
            render_longform_chapter(timings, codes, wav, out, "مقدمة", 1, total_chapters=5, fps=10)
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 1000)

    def test_friday_skips_daily_short_and_publishes_longform_and_promo(self):
        friday_dz = datetime(2026, 12, 18, 17, 0, 0, tzinfo=ALGERIA_TZ)  # Friday
        self.assertEqual(friday_dz.weekday(), 4)

        with patch("src.pipeline.runner.build_router", return_value=MagicMock()), \
             patch("src.pipeline.runner.TelegramNotifier") as mock_notif, \
             patch("src.pipeline.runner.select_topic") as mock_daily_topic, \
             patch("src.pipeline.runner.run_friday_release", return_value="runs/weekly_2026_W51/longform_final.mp4") as mock_fri:
            out = run_pipeline(publish=True, day_mode="auto", now_algeria=friday_dz)
            mock_daily_topic.assert_not_called()
            mock_fri.assert_called_once()
            self.assertIn("longform_final.mp4", out)

    def test_incremental_weekly_stages_saturday_only_writes_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            mock_router = MagicMock()
            mock_router.slots_by_provider = {}
            topic = {"topic_id": "t1", "title_ar": "عنوان طويل", "news_hook_ar": "خطاف الخبر", "concept_ar": "شرح المفهوم", "source_url": "https://x.com"}
            lf_script = {
                "youtube_title": "عنوان يوتيوب طويل",
                "youtube_description": "وصف طويل",
                "promo_hook_ar": "هل سمعت بهذا التطور الجديد",
                "chapters": [{"chapter_num": i, "title_ar": f"فصل {i}", "shots": [{"text": "جملة أولى قصيرة", "keyword": "جملة", "visual_idea": "circle"}]} for i in range(1, 6)],
            }
            promo_script = {"youtube_title": "برومو الجمعة", "youtube_description": "شاهد الآن", "shots": [{"sec": 0, "text": "جملة برومو", "keyword": "برومو", "visual_idea": "arrow"}]}

            with patch("src.pipeline.longform.select_topic", return_value=topic), \
                 patch("src.pipeline.longform.generate_longform_script", return_value=lf_script), \
                 patch("src.pipeline.longform.generate_script", return_value=promo_script):
                res = advance_weekly_longform(mock_router, weekday=5, week_key="weekly_test", base_dir=tmp)
                self.assertEqual(res["stage_done"], "scripts")
                self.assertTrue(os.path.exists(res["longform_script_path"]))
                self.assertTrue(os.path.exists(res["promo_script_path"]))


if __name__ == "__main__":
    unittest.main()
