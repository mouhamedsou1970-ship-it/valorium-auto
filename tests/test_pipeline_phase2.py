import json
import os
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf

from src.pipeline.renderer import render_video
from src.pipeline.runner import run_pipeline
from src.pipeline.scene_drawer import FALLBACK_CODE, compile_scene_fn
from src.pipeline.topic_fetcher import load_history_ids
from src.pipeline.word_aligner import align_script_to_audio


class TestPipelinePhase2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_word_aligner_and_renderer_end_to_end(self):
        # Create 3.0s dummy speech-like wav with 2 bursts
        sr = 24000
        wav = np.zeros(int(3.0 * sr), dtype=np.float32)
        t1 = np.linspace(0, 0.9, int(0.9 * sr))
        wav[int(0.1 * sr):int(1.0 * sr)] = 0.2 * np.sin(2 * np.pi * 220 * t1)
        wav[int(1.6 * sr):int(2.5 * sr)] = 0.2 * np.sin(2 * np.pi * 220 * t1)
        vo_path = os.path.join(self.tmp.name, "vo.wav")
        sf.write(vo_path, wav, sr)

        shots = [
            {"sec": 0, "text": "هل يفهم الذكاء الاصطناعي كلماتك؟", "keyword": "كلماتك"},
            {"sec": 4, "text": "تابعنا في قناة فالوريوم", "keyword": "فالوريوم"},
        ]
        timings = align_script_to_audio(shots, vo_path, groq_api_key="")
        self.assertEqual(len(timings["shots"]), 2)
        self.assertGreater(timings["total_duration"], 3.0)

        out_mp4 = os.path.join(self.tmp.name, "out.mp4")
        scenes = [FALLBACK_CODE, FALLBACK_CODE]
        render_video(timings, scenes, vo_path, out_mp4, episode_num=7, logo_path="assets/valorium_logo.png")
        self.assertTrue(os.path.exists(out_mp4))
        self.assertGreater(os.path.getsize(out_mp4), 10000)

    def test_checkpoint_resume_skips_completed_stages(self):
        orig_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        try:
            run_dir = os.path.join("runs", "resume_test")
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "01_topic.json"), "w", encoding="utf-8") as f:
                json.dump({"topic_id": "t1", "title_ar": "x", "news_hook_ar": "y", "concept_ar": "z", "source_url": ""}, f)
            with open(os.path.join(run_dir, "02_script.json"), "w", encoding="utf-8") as f:
                json.dump({"youtube_title": "Test", "youtube_description": "Desc", "shots": [{"sec": 0, "text": "أهلا بكم", "keyword": "بكم"}]}, f)
            sr = 24000
            sf.write(os.path.join(run_dir, "03_audio.wav"), np.zeros(sr, dtype=np.float32), sr)
            with open(os.path.join(run_dir, "04_timings.json"), "w", encoding="utf-8") as f:
                json.dump({"total_duration": 1.0, "shots": [{"sec": 0, "text": "أهلا بكم", "keyword": "بكم", "start": 0.0, "end": 0.8, "vis_start": 0.0, "vis_end": 1.0, "words": [{"raw": "أهلا", "t": 0.0, "kw": False}]}]}, f)
            with open(os.path.join(run_dir, "05_scenes.json"), "w", encoding="utf-8") as f:
                json.dump([FALLBACK_CODE], f)
            with open(os.path.join(run_dir, "06_final.mp4"), "wb") as f:
                f.write(b"ALREADY_DONE")

            with patch("src.pipeline.runner.build_router") as mock_r, \
                 patch("src.pipeline.runner.select_topic") as mock_t, \
                 patch("src.pipeline.runner.render_video") as mock_v:
                out = run_pipeline(run_id="resume_test")
                mock_t.assert_not_called()
                mock_v.assert_not_called()
                self.assertTrue(out.endswith("06_final.mp4"))
        finally:
            os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
