from __future__ import annotations
from typing import Any, Dict, List
import numpy as np
import soundfile as sf


def build_audio_mix(vo_path: str, shots: List[Dict[str, Any]], total_dur: float, out_path: str) -> str:
    """Mixes voiceover with locally synthesized SFX (swish, pop, drop, chime) and auto-ducks during speech."""
    vo, sr = sf.read(vo_path)
    if vo.ndim > 1:
        vo = vo.mean(axis=1)
    target_len = int(np.ceil(total_dur * sr))
    if len(vo) < target_len:
        vo = np.pad(vo, (0, target_len - len(vo)))
    else:
        vo = vo[:target_len]

    sfx = np.zeros(target_len, dtype=np.float32)

    def add_sfx(arr: np.ndarray, t_sec: float, gain: float = 0.2) -> None:
        idx = int(t_sec * sr)
        if idx < 0 or idx >= target_len:
            return
        n = min(len(arr), target_len - idx)
        sfx[idx:idx+n] += arr[:n] * gain

    def make_swish(dur: float = 0.28) -> np.ndarray:
        n = int(dur * sr)
        t = np.linspace(0, dur, n)
        noise = np.random.randn(n)
        env = np.sin(np.pi * t / dur) ** 2
        return ((np.sin(2 * np.pi * (280 + 700 * (t / dur)) * t) * 0.35 + noise * 0.14) * env).astype(np.float32)

    def make_pop(dur: float = 0.11) -> np.ndarray:
        n = int(dur * sr)
        t = np.linspace(0, dur, n)
        return (np.sin(2 * np.pi * (540 * np.exp(-18 * t) + 230) * t) * np.exp(-26 * t)).astype(np.float32)

    def make_drop(dur: float = 0.35) -> np.ndarray:
        n = int(dur * sr)
        t = np.linspace(0, dur, n)
        return (np.sin(2 * np.pi * (175 * np.exp(-6 * t) + 54) * t) * np.exp(-7 * t)).astype(np.float32)

    def make_chime(dur: float = 0.9) -> np.ndarray:
        n = int(dur * sr)
        t = np.linspace(0, dur, n)
        env = np.exp(-3.5 * t) * (1 - np.exp(-60 * t))
        sig = np.sin(2 * np.pi * 523.25 * t) * 0.45 + np.sin(2 * np.pi * 659.25 * t) * 0.35 + np.sin(2 * np.pi * 783.99 * t) * 0.30
        return (sig * env).astype(np.float32)

    swish, pop, drop, chime = make_swish(), make_pop(), make_drop(), make_chime()
    prev_sec = 0
    for i, sh in enumerate(shots):
        if i > 0:
            add_sfx(swish, sh["vis_start"], gain=0.16)
        if sh["sec"] != prev_sec:
            add_sfx(chime if sh["sec"] == 4 else drop, sh["vis_start"], gain=0.22)
            prev_sec = sh["sec"]
        for w in sh["words"]:
            if w.get("kw"):
                add_sfx(pop, w["t"] + 0.06, gain=0.18)

    win = max(1, int(0.04 * sr))
    env_vo = np.convolve(np.abs(vo), np.ones(win) / win, mode="same")
    duck = 1.0 - 0.65 * np.clip(env_vo / 0.08, 0.0, 1.0)
    mix = vo * 0.95 + sfx * duck
    peak = np.max(np.abs(mix))
    if peak > 0.92:
        mix = mix * (0.92 / peak)
    sf.write(out_path, mix, sr)
    return out_path
