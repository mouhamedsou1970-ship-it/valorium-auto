from __future__ import annotations
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List
from PIL import Image, ImageDraw, ImageFont
from ..models.base import ModelRequest, TaskType
from ..models.router import ModelRouter
from ..models.validators import validate_json_output
from ..tts.synthesizer import TTSSynthesizer
from .renderer import _pick_font, _make_glow
from .scene_drawer import compile_scene_fn, generate_scene_code
from .script_writer import generate_script
from .topic_fetcher import select_topic
from .visual_critic import review_and_repair_scenes
from .word_aligner import align_script_to_audio

LONGFORM_SCRIPT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["youtube_title", "youtube_description", "chapters", "promo_hook_ar"],
    "properties": {
        "youtube_title": {"type": "string", "minLength": 5},
        "youtube_description": {"type": "string", "minLength": 10},
        "promo_hook_ar": {"type": "string", "minLength": 10},
        "chapters": {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {
                "type": "object",
                "required": ["chapter_num", "title_ar", "shots"],
                "properties": {
                    "chapter_num": {"type": "integer", "minimum": 1, "maximum": 5},
                    "title_ar": {"type": "string", "minLength": 4},
                    "shots": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 8,
                        "items": {
                            "type": "object",
                            "required": ["text", "keyword", "visual_idea"],
                            "properties": {
                                "text": {"type": "string", "minLength": 6},
                                "keyword": {"type": "string", "minLength": 2},
                                "visual_idea": {"type": "string", "minLength": 5},
                            },
                        },
                    },
                },
            },
        },
    },
}


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def current_week_key(now: datetime | None = None) -> str:
    dt = now or datetime.now(timezone.utc)
    iso = dt.isocalendar()
    return f"weekly_{iso.year}_W{iso.week:02d}"


def generate_longform_script(router: ModelRouter, topic: Dict[str, Any]) -> Dict[str, Any]:
    prompt = (
        "اكتب سيناريو فيديو يوتيوب عربي طويل (16:9، مدة 4-6 دقائق) لقناة AI VALORIUM "
        "بأسلوب عميق وشيق من 5 فصول:\n"
        "1. الخطاف والمشكلة (من الخبر)\n"
        "2. المفهوم الأساسي وآلية العمل\n"
        "3. التطبيق الواقعي والمثال العملي\n"
        "4. التحديات والحدود التقنية\n"
        "5. المستقبل والخلاصة + دعوة لمتابعة فالوريوم\n\n"
        f"الموضوع: {topic['title_ar']}\n"
        f"زاوية الخبر: {topic['news_hook_ar']}\n"
        f"المفهوم العلمي: {topic['concept_ar']}\n\n"
        "أرجع JSON فقط مطابقاً للمخطط (5 فصول، في كل فصل 3 إلى 5 جمل قصيرة، مع keyword حرفية وvisual_idea واضحة، وpromo_hook_ar للريلز الترويجي)."
    )
    resp = router.call(ModelRequest(task=TaskType.SCRIPT, prompt=prompt, json_schema=LONGFORM_SCRIPT_SCHEMA, max_tokens=4096))
    data = validate_json_output(resp.text, LONGFORM_SCRIPT_SCHEMA)
    for ch in data["chapters"]:
        for sh in ch["shots"]:
            sh["text"] = sh["text"].replace(".", "").replace("!", "").strip()
    return data


def render_longform_chapter(
    timings: Dict[str, Any],
    scenes_code: List[str],
    audio_path: str,
    out_mp4: str,
    chapter_title: str,
    chapter_num: int,
    total_chapters: int = 5,
    fps: int = 30,
) -> None:
    """
    Renders a single 1920x1080 widescreen chapter in Valorium's dark-tech style:
    - Top chapter progress bar & Arabic chapter title
    - Left half (x=540, y=580): animated vector illustration on subtle glow
    - Right half (x=1400, y=540): crisp Arabic narration text + highlighted keyword
    """
    W, H = 1920, 1080
    BG = (10, 11, 20)
    CYAN = (34, 211, 238)
    WHITE = (255, 255, 255)
    DIM_WHITE = (203, 213, 225)

    font_ar = ImageFont.truetype(_pick_font([
        "/usr/share/fonts/truetype/noto/NotoKufiArabic-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]), 48)
    font_ch = ImageFont.truetype(_pick_font([
        "/usr/share/fonts/truetype/noto/NotoKufiArabic-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]), 34)

    shots = timings["shots"]
    total_dur = max(float(timings.get("total_duration") or timings.get("total_dur") or 3.0), 1.0)
    total_frames = max(1, int(math.ceil(total_dur * fps)))
    scene_fns = [compile_scene_fn(c) for c in scenes_code]
    glow = _make_glow(CYAN, cx=520, cy=560, radius=420, alpha_max=48)

    # Note: scene_drawer uses CX=540, CY=1210 for 9:16; we render onto a 1080x1920 sub-canvas and crop/fit into left widescreen panel
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
        "-i", audio_path,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    for fi in range(total_frames):
        t = fi / fps
        frame = Image.new("RGBA", (W, H), BG + (255,))
        frame.alpha_composite(glow)
        d = ImageDraw.Draw(frame, "RGBA")

        # Top progress bar
        d.rectangle([80, 56, W - 80, 66], fill=(30, 41, 59, 255))
        prog_w = int((W - 160) * ((chapter_num - 1 + min(1.0, t / total_dur)) / total_chapters))
        d.rectangle([80, 56, 80 + prog_w, 66], fill=CYAN + (255,))
        d.text((W - 85, 105), f"الفصل {chapter_num}/{total_chapters}: {chapter_title}", fill=CYAN + (255,), font=font_ch, anchor="rm")

        # Active shot
        active_idx = len(shots) - 1
        for idx, sh in enumerate(shots):
            if float(sh["start"]) <= t <= float(sh["end"]):
                active_idx = idx
                break
        sh = shots[active_idx]
        t_local = max(0.0, t - float(sh["start"]))
        p_build = min(1.0, t_local / 0.45)

        # Draw vector scene onto virtual 1080x1920 canvas centered around (540, 1210), then crop [140:940, 860:1560] -> paste on left panel
        virt = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        vd = ImageDraw.Draw(virt, "RGBA")
        try:
            scene_fns[active_idx](vd, p_build, t_local)
        except Exception:
            pass
        crop = virt.crop((140, 860, 940, 1560)).resize((740, 648), Image.Resampling.LANCZOS)
        frame.alpha_composite(crop, (140, 240))

        # Right panel: wrapped Arabic text
        words = sh["text"].split()
        lines: List[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if len(cand) <= 26:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)

        y0 = 540 - (len(lines) * 72) // 2
        for li, line in enumerate(lines):
            col = CYAN if sh.get("keyword", "") in line else WHITE
            d.text((1380, y0 + li * 72), line, fill=col + (255,), font=font_ar, anchor="mm")

        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg longform failed ({rc}): {err[-400:]}")


def concat_chapters_mp4(chapter_mp4s: List[str], out_mp4: str, logo_path: str = "assets/valorium_logo.png") -> None:
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    list_txt = out_mp4 + ".concat.txt"
    with open(list_txt, "w", encoding="utf-8") as f:
        for p in chapter_mp4s:
            f.write(f"file '{os.path.abspath(p)}'\n")
    r = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", out_mp4],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg concat failed: {r.stderr[-300:]}")


def advance_weekly_longform(
    router: ModelRouter,
    weekday: int,
    week_key: str | None = None,
    base_dir: str = "runs",
) -> Dict[str, Any]:
    """
    Incremental weekly builder for Friday's long-form 16:9 video + 9:16 promo Reel:
    Monday=0 ... Sunday=6 in Python datetime.weekday():
      - Saturday (5): Topic + Longform Script + Promo Script
      - Sunday   (6): TTS + Alignment for Chapters 1-2 + Promo TTS/Alignment
      - Monday   (0): TTS + Alignment for Chapters 3-5
      - Tuesday  (1): Scenes + Critic for Chapters 1-2 + Promo Scenes
      - Wednesday(2): Scenes + Critic for Chapters 3-5
      - Thursday (3): Render all chapters + concat longform_final.mp4 + promo_reel_final.mp4
      - Friday   (4): Ensure all steps complete (catch-up if any day missed) -> ready to publish!
    """
    wk = week_key or current_week_key()
    wdir = os.path.join(base_dir, wk)
    os.makedirs(wdir, exist_ok=True)

    p_topic = os.path.join(wdir, "01_topic.json")
    p_script = os.path.join(wdir, "02_longform_script.json")
    p_promo_script = os.path.join(wdir, "promo_02_script.json")

    groq_slots = router.slots_by_provider.get("groq", [])
    groq_key = groq_slots[0].secret if groq_slots else ""
    synth = TTSSynthesizer(router)

    def ensure_scripts():
        if not os.path.exists(p_topic):
            topic = select_topic(router)
            _save_json(p_topic, topic)
        else:
            topic = _load_json(p_topic)

        if not os.path.exists(p_script):
            lf_script = generate_longform_script(router, topic)
            _save_json(p_script, lf_script)
        else:
            lf_script = _load_json(p_script)

        if not os.path.exists(p_promo_script):
            promo_topic = {
                "topic_id": f"{topic['topic_id']}-promo",
                "title_ar": f"ملخص حلقة الجمعة: {topic['title_ar']}",
                "news_hook_ar": lf_script["promo_hook_ar"],
                "concept_ar": f"تشويق لحلقة فالوريوم الكاملة على يوتيوب حول {topic['concept_ar']}",
                "source_url": topic.get("source_url", ""),
            }
            promo_sc = generate_script(router, promo_topic)
            _save_json(p_promo_script, promo_sc)
        else:
            promo_sc = _load_json(p_promo_script)
        return topic, lf_script, promo_sc

    def ensure_chapter_audio(ch_idx: int, lf_script: Dict[str, Any]):
        ch = lf_script["chapters"][ch_idx]
        p_wav = os.path.join(wdir, f"ch{ch_idx+1}_audio.wav")
        p_tim = os.path.join(wdir, f"ch{ch_idx+1}_timings.json")
        if not os.path.exists(p_wav):
            synth.synthesize("\n".join(s["text"] for s in ch["shots"]), p_wav, gemini_voice="Kore")
        if not os.path.exists(p_tim):
            tim = align_script_to_audio(ch["shots"], p_wav, groq_api_key=groq_key)
            _save_json(p_tim, tim)

    def ensure_promo_audio(promo_sc: Dict[str, Any]):
        p_wav = os.path.join(wdir, "promo_03_audio.wav")
        p_tim = os.path.join(wdir, "promo_04_timings.json")
        if not os.path.exists(p_wav):
            synth.synthesize("\n".join(s["text"] for s in promo_sc["shots"]), p_wav, gemini_voice="Kore")
        if not os.path.exists(p_tim):
            tim = align_script_to_audio(promo_sc["shots"], p_wav, groq_api_key=groq_key)
            _save_json(p_tim, tim)

    def ensure_chapter_scenes(ch_idx: int):
        p_tim = os.path.join(wdir, f"ch{ch_idx+1}_timings.json")
        p_sc = os.path.join(wdir, f"ch{ch_idx+1}_scenes.json")
        p_cr = os.path.join(wdir, f"ch{ch_idx+1}_critic.json")
        tim = _load_json(p_tim)
        if not os.path.exists(p_sc):
            codes = [generate_scene_code(router, sh) for sh in tim["shots"]]
            _save_json(p_sc, codes)
        else:
            codes = _load_json(p_sc)
        if not os.path.exists(p_cr):
            res = review_and_repair_scenes(router, tim, codes, episode_num=ch_idx + 1)
            _save_json(p_sc, res["scenes_code"])
            _save_json(p_cr, res["reports"])

    def ensure_promo_scenes():
        p_tim = os.path.join(wdir, "promo_04_timings.json")
        p_sc = os.path.join(wdir, "promo_05_scenes.json")
        tim = _load_json(p_tim)
        if not os.path.exists(p_sc):
            codes = [generate_scene_code(router, sh) for sh in tim["shots"]]
            _save_json(p_sc, codes)

    def ensure_render_all(lf_script: Dict[str, Any]):
        ch_mp4s: List[str] = []
        for idx, ch in enumerate(lf_script["chapters"]):
            c_mp4 = os.path.join(wdir, f"ch{idx+1}.mp4")
            if not os.path.exists(c_mp4):
                render_longform_chapter(
                    timings=_load_json(os.path.join(wdir, f"ch{idx+1}_timings.json")),
                    scenes_code=_load_json(os.path.join(wdir, f"ch{idx+1}_scenes.json")),
                    audio_path=os.path.join(wdir, f"ch{idx+1}_audio.wav"),
                    out_mp4=c_mp4,
                    chapter_title=ch["title_ar"],
                    chapter_num=idx + 1,
                    total_chapters=len(lf_script["chapters"]),
                )
            ch_mp4s.append(c_mp4)
        p_long = os.path.join(wdir, "longform_final.mp4")
        if not os.path.exists(p_long):
            concat_chapters_mp4(ch_mp4s, p_long)

        p_promo = os.path.join(wdir, "promo_reel_final.mp4")
        if not os.path.exists(p_promo):
            from .renderer import render_video
            render_video(
                _load_json(os.path.join(wdir, "promo_04_timings.json")),
                _load_json(os.path.join(wdir, "promo_05_scenes.json")),
                os.path.join(wdir, "promo_03_audio.wav"),
                p_promo,
                episode_num=99,
            )
        return p_long, p_promo

    # Execute incremental step based on weekday (or catch-up on Thursday/Friday)
    _, lf_script, promo_sc = ensure_scripts()
    stage_done = "scripts"

    if weekday in (6, 0, 1, 2, 3, 4):  # Sun..Fri: ch1-2 audio + promo audio
        ensure_chapter_audio(0, lf_script)
        ensure_chapter_audio(1, lf_script)
        ensure_promo_audio(promo_sc)
        stage_done = "audio_part1"

    if weekday in (0, 1, 2, 3, 4):  # Mon..Fri: ch3-5 audio
        for i in (2, 3, 4):
            ensure_chapter_audio(i, lf_script)
        stage_done = "audio_part2"

    if weekday in (1, 2, 3, 4):  # Tue..Fri: ch1-2 scenes + promo scenes
        ensure_chapter_scenes(0)
        ensure_chapter_scenes(1)
        ensure_promo_scenes()
        stage_done = "scenes_part1"

    if weekday in (2, 3, 4):  # Wed..Fri: ch3-5 scenes
        for i in (2, 3, 4):
            ensure_chapter_scenes(i)
        stage_done = "scenes_part2"

    longform_mp4, promo_mp4 = "", ""
    if weekday in (3, 4):  # Thu..Fri: render final MP4s
        longform_mp4, promo_mp4 = ensure_render_all(lf_script)
        stage_done = "rendered"

    return {
        "week_key": wk,
        "weekday": weekday,
        "stage_done": stage_done,
        "longform_mp4": longform_mp4,
        "promo_mp4": promo_mp4,
        "longform_script_path": p_script,
        "promo_script_path": p_promo_script,
    }
