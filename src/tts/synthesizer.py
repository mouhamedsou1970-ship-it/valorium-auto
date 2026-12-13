from __future__ import annotations
import asyncio
import os
import wave
from typing import Tuple
from ..models.base import ModelRequest, TaskType
from ..models.errors import AllModelsExhaustedError
from ..models.router import ModelRouter


class TTSSynthesizer:
    """
    Voice synthesis fallback chain:
    1. Gemini TTS (voice: Kore) via ModelRouter
    2. edge-tts (consistent Arabic voice: ar-SA-HamedNeural)
    Uses ONE consistent voice for the entire video.
    """

    def __init__(self, router: ModelRouter, edge_voice: str = "ar-SA-HamedNeural"):
        self.router = router
        self.edge_voice = edge_voice

    def synthesize(self, full_script: str, out_path: str, gemini_voice: str = "Kore") -> Tuple[str, str]:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        # 1. Try Gemini TTS via ModelRouter
        try:
            req = ModelRequest(task=TaskType.TTS, prompt=full_script, voice_name=gemini_voice, timeout_sec=60)
            resp = self.router.call(req)
            if resp.audio_bytes:
                if "pcm" in (resp.audio_mime or "").lower():
                    with wave.open(out_path, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(24000)
                        wf.writeframes(resp.audio_bytes)
                else:
                    with open(out_path, "wb") as f:
                        f.write(resp.audio_bytes)
                return out_path, f"gemini:{resp.model_id}:{gemini_voice}"
        except AllModelsExhaustedError:
            pass
        except Exception:
            pass

        # 2. Fallback to edge-tts (single consistent voice for entire video)
        mp3_tmp = out_path + ".mp3"
        async def _run_edge():
            import edge_tts
            comm = edge_tts.Communicate(full_script, self.edge_voice)
            await comm.save(mp3_tmp)

        asyncio.run(_run_edge())
        if out_path.lower().endswith(".wav"):
            import subprocess
            subprocess.run(
                ["ffmpeg", "-y", "-i", mp3_tmp, "-ar", "24000", "-ac", "1", out_path],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            os.remove(mp3_tmp)
        else:
            os.replace(mp3_tmp, out_path)
        return out_path, f"edge-tts:{self.edge_voice}"
