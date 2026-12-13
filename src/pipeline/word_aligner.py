from __future__ import annotations
import difflib
import os
import re
import unicodedata
from typing import Any, Dict, List, Tuple
import numpy as np
import requests
import soundfile as sf


def _norm(s: str) -> str:
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = re.sub(r"[\u0640]", "", s).replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    return re.sub(r"[^\w]", "", s).replace("ة", "ه").replace("ى", "ي")


def _groq_whisper_words(audio_path: str, groq_key: str) -> List[Dict[str, Any]]:
    with open(audio_path, "rb") as f:
        r = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {groq_key}"},
            files={"file": (os.path.basename(audio_path), f, "audio/wav")},
            data={
                "model": "whisper-large-v3",
                "language": "ar",
                "response_format": "verbose_json",
                "timestamp_granularities[]": "word",
            },
            timeout=60,
        )
    if r.status_code != 200:
        raise RuntimeError(f"Groq Whisper failed ({r.status_code}): {r.text[:160]}")
    words = r.json().get("words", [])
    return [{"w": w.get("word", ""), "start": float(w["start"]), "end": float(w["end"])} for w in words if w.get("word")]


def _detect_energy_segments(audio_path: str, target_count: int) -> List[Tuple[float, float]]:
    data, sr = sf.read(audio_path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur = len(data) / sr
    win = int(0.02 * sr)
    rms = np.array([np.sqrt(np.mean(data[i:i+win] ** 2)) for i in range(0, max(1, len(data) - win), win)])
    speech = rms > 0.012
    best: List[Tuple[float, float]] = []
    for gap_tol in range(8, 28, 2):
        segs = []
        in_s, start, last = False, 0, 0
        for i, s in enumerate(speech):
            if s:
                if not in_s:
                    in_s, start = True, i
                last = i
            else:
                if in_s and (i - last) > gap_tol:
                    if last - start >= 4:
                        segs.append((start * 0.02, (last + 1) * 0.02))
                    in_s = False
        if in_s:
            segs.append((start * 0.02, (last + 1) * 0.02))
        if len(segs) == target_count:
            return segs
        if not best or abs(len(segs) - target_count) < abs(len(best) - target_count):
            best = segs

    # Fallback: distribute proportionally if segment count doesn't match
    if len(best) != target_count:
        step = dur / max(1, target_count)
        return [(i * step, (i + 1) * step - 0.15) for i in range(target_count)]
    return best


def align_script_to_audio(
    shots: List[Dict[str, Any]],
    audio_path: str,
    groq_api_key: str = "",
    sync_offset: float = -0.08,
) -> Dict[str, Any]:
    """
    Produces word-level and shot-level timings.
    Uses Groq whisper-large-v3 when available, with local energy-envelope alignment fallback.
    """
    data, sr = sf.read(audio_path)
    audio_dur = len(data) / sr
    total_dur = audio_dur + 0.85

    whisper_words: List[Dict[str, Any]] = []
    if groq_api_key:
        try:
            whisper_words = _groq_whisper_words(audio_path, groq_api_key)
        except Exception:
            whisper_words = []

    if whisper_words:
        # Align flat script words to Whisper words using fuzzy matching
        flat_words = [w for sh in shots for w in sh["text"].split()]
        A = [_norm(w) for w in flat_words]
        B = [_norm(ww["w"]) for ww in whisper_words]
        n, m = len(A), len(B)
        dp = [[0.0] * (m + 1) for _ in range(n + 1)]
        bt = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = i * -0.6
            bt[i][0] = 1
        for j in range(1, m + 1):
            dp[0][j] = j * -0.6
            bt[0][j] = 2
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                s = difflib.SequenceMatcher(None, A[i - 1], B[j - 1]).ratio()
                c = (dp[i - 1][j - 1] + (2 * s - 1 if s >= 0.5 else -1), dp[i - 1][j] - 0.6, dp[i][j - 1] - 0.6)
                k = max(range(3), key=lambda x: c[x])
                dp[i][j], bt[i][j] = c[k], k
        pairs, i, j = {}, n, m
        while i > 0 or j > 0:
            k = bt[i][j] if i > 0 and j > 0 else (1 if i > 0 else 2)
            if k == 0:
                if difflib.SequenceMatcher(None, A[i - 1], B[j - 1]).ratio() >= 0.55:
                    pairs[i - 1] = j - 1
                i -= 1
                j -= 1
            elif k == 1:
                i -= 1
            else:
                j -= 1

        times: List[float] = [0.0] * n
        anchors = sorted(pairs)
        if not anchors:
            step = audio_dur / max(1, n)
            times = [max(0.0, idx * step + sync_offset) for idx in range(n)]
        else:
            for idx in anchors:
                times[idx] = max(0.0, whisper_words[pairs[idx]]["start"] + sync_offset)
            # Interpolate gaps
            for a, b in zip([0] + anchors, anchors + [n - 1]):
                t0 = 0.0 if a == 0 and 0 not in pairs else times[a]
                t1 = audio_dur if b == n - 1 and (n - 1) not in pairs else times[b]
                span = max(0.1, t1 - t0)
                cnt = max(1, b - a)
                for k in range(a, b + 1):
                    if k not in pairs:
                        times[k] = t0 + span * ((k - a) / cnt)

        # Pack back into shots
        cursor = 0
        aligned_shots = []
        for idx, sh in enumerate(shots):
            ws = sh["text"].split()
            w_entries = []
            kw_marked = False
            for w in ws:
                wt = max(0.0, times[cursor])
                cursor += 1
                clean_w = w.strip("؟!.,،:")
                is_kw = (not kw_marked) and (sh["keyword"] in clean_w)
                if is_kw:
                    kw_marked = True
                w_entries.append({"raw": w, "t": wt, "kw": is_kw})
            sh_start = w_entries[0]["t"] if w_entries else 0.0
            sh_end = w_entries[-1]["t"] + 0.35 if w_entries else sh_start + 2.5
            aligned_shots.append({**sh, "start": sh_start, "end": sh_end, "words": w_entries})
    else:
        segs = _detect_energy_segments(audio_path, len(shots))
        aligned_shots = []
        for sh, (s, e) in zip(shots, segs):
            ws = sh["text"].split()
            weights = [max(2, len(w)) for w in ws]
            tot = max(1, sum(weights))
            span = max(0.6, e - s)
            acc = 0.0
            w_entries = []
            kw_marked = False
            for w, wt_len in zip(ws, weights):
                wt = max(0.0, s + span * (acc / tot) + sync_offset)
                acc += wt_len
                clean_w = w.strip("؟!.,،:")
                is_kw = (not kw_marked) and (sh["keyword"] in clean_w)
                if is_kw:
                    kw_marked = True
                w_entries.append({"raw": w, "t": wt, "kw": is_kw})
            aligned_shots.append({**sh, "start": s, "end": e, "words": w_entries})

    # Contiguous display boundaries
    for i in range(len(aligned_shots)):
        aligned_shots[i]["vis_start"] = 0.0 if i == 0 else (aligned_shots[i - 1]["end"] + aligned_shots[i]["start"]) / 2.0
        aligned_shots[i]["vis_end"] = (
            (aligned_shots[i]["end"] + aligned_shots[i + 1]["start"]) / 2.0
            if i < len(aligned_shots) - 1
            else total_dur
        )

    return {"total_duration": total_dur, "shots": aligned_shots}
