from __future__ import annotations
import math
import os
import subprocess
from typing import Any, Dict, List
from PIL import Image, ImageDraw, ImageFont
from .scene_drawer import compile_scene_fn
from .sfx import build_audio_mix

W, H = 1080, 1920
FPS = 30
BG_COLOR = (11, 31, 63)
TEXT_COLOR = (234, 246, 255)
CYAN = (34, 211, 238)
SECTION_COLORS = [(34, 211, 238), (56, 189, 248), (129, 140, 248), (52, 211, 153), (34, 211, 238)]


def _pick_font(candidates: List[str]) -> str:
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No font found in {candidates}")


FONT_AR_PATH = _pick_font([
    "assets/fonts/Tajawal-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoKufiArabic-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
])
FONT_MONO_PATH = _pick_font([
    "assets/fonts/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
])


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _ease_out(t: float) -> float:
    t = _clamp(t)
    return 1.0 - (1.0 - t) ** 3


def _lerp_color(c1, c2, t: float):
    t = _clamp(t)
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def _make_glow(color, cx=540, cy=1180, radius=520, alpha_max=58):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in range(16, 0, -1):
        r = int(radius * i / 16)
        a = int(alpha_max * ((1 - i / 16) ** 1.6))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(color[0], color[1], color[2], a))
    return layer


def render_video(
    timings: Dict[str, Any],
    scenes_code: List[str],
    vo_path: str,
    out_mp4: str,
    episode_num: int = 1,
    logo_path: str = "assets/valorium_logo.png",
) -> str:
    shots = timings["shots"]
    total_dur = float(timings["total_duration"])
    total_frames = int(math.ceil(total_dur * FPS))

    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    audio_mix = out_mp4 + ".mix.wav"
    build_audio_mix(vo_path, shots, total_dur, audio_mix)

    font_mono = ImageFont.truetype(FONT_MONO_PATH, 26)
    glow_cache = [_make_glow(c) for c in SECTION_COLORS]
    scene_fns = [compile_scene_fn(code) for code in scenes_code]

    logo_img = None
    if os.path.exists(logo_path):
        logo_img = Image.open(logo_path).convert("RGBA")

    # Pre-layout RTL text lines per shot
    for sh in shots:
        for fsize in (84, 76, 70):
            f = ImageFont.truetype(FONT_AR_PATH, fsize)
            lines, cur_line, cur_w, space_w = [], [], 0, 20
            for w in sh["words"]:
                shaped = w["raw"].replace(".", "").replace("!", "")
                w["shaped"] = shaped
                bb = f.getbbox(shaped)
                ww, wh = bb[2] - bb[0], bb[3] - bb[1]
                if cur_line and cur_w + space_w + ww > 900:
                    lines.append((cur_line, cur_w))
                    cur_line, cur_w = [(w, ww, wh)], ww
                else:
                    cur_w = cur_w + (space_w if cur_line else 0) + ww
                    cur_line.append((w, ww, wh))
            if cur_line:
                lines.append((cur_line, cur_w))
            if len(lines) <= 3 or fsize == 70:
                sh["font_size"] = fsize
                sh["lines"] = lines
                break

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", audio_mix,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    cur_idx = 0
    font_cache: Dict[int, ImageFont.FreeTypeFont] = {}
    def get_f(sz: int):
        if sz not in font_cache:
            font_cache[sz] = ImageFont.truetype(FONT_AR_PATH, sz)
        return font_cache[sz]

    for f_idx in range(total_frames):
        t = f_idx / FPS
        while cur_idx < len(shots) - 1 and t >= shots[cur_idx]["vis_end"]:
            cur_idx += 1
        sh = shots[cur_idx]
        t_loc = max(0.0, t - sh["vis_start"])
        sec_idx = sh["sec"]
        sec_color = SECTION_COLORS[sec_idx]
        if cur_idx > 0 and shots[cur_idx - 1]["sec"] != sec_idx and t_loc < 1.2:
            sec_color = _lerp_color(SECTION_COLORS[shots[cur_idx - 1]["sec"]], sec_color, _ease_out(t_loc / 1.2))

        frame = Image.new("RGBA", (W, H), BG_COLOR + (255,))
        frame = Image.alpha_composite(frame, glow_cache[sec_idx])
        d = ImageDraw.Draw(frame, "RGBA")

        # Sliding dot grid
        dx_off, dy_off = int((t * 14) % 72), int((t * 10) % 72)
        for gx in range(dx_off, W, 72):
            for gy in range(230 + dy_off, H - 380, 72):
                d.ellipse([gx - 2, gy - 2, gx + 2, gy + 2], fill=(234, 246, 255, 24))

        # Top HUD
        hud_y = 228
        d.text((70, hud_y), f"// {episode_num:02d} · AI VALORIUM", font=font_mono, fill=sec_color)
        for si in range(5):
            dx, dy = W - 70 - (4 - si) * 26, hud_y + 14
            if si == sec_idx:
                d.ellipse([dx - 8, dy - 8, dx + 8, dy + 8], fill=sec_color)
            else:
                d.ellipse([dx - 5, dy - 5, dx + 5, dy + 5], fill=(234, 246, 255, 70))
        d.rounded_rectangle([70, hud_y + 42, W - 70, hud_y + 47], radius=2, fill=(234, 246, 255, 40))
        pw = int((W - 140) * _clamp(t / total_dur))
        if pw > 4:
            d.rounded_rectangle([70, hud_y + 42, 70 + pw, hud_y + 47], radius=2, fill=sec_color)

        # RTL animated text block at 33.5%
        fsize = sh["font_size"]
        f_ar = get_f(fsize)
        line_h = int(fsize * 1.42)
        block_top = int(H * 0.335) - (len(sh["lines"]) * line_h) // 2
        for li, (line_words, line_w) in enumerate(sh["lines"]):
            cx = (W + line_w) // 2
            by = block_top + li * line_h
            for w_info, ww, _ in line_words:
                cx -= ww
                wt = w_info["t"]
                if t >= wt:
                    prog = _ease_out((t - wt) / 0.28)
                    alpha = int(255 * prog)
                    dy = int(24 * (1.0 - prog))
                    if w_info["kw"]:
                        pop = 1.0 + 0.10 * math.sin(math.pi * _clamp((t - wt) / 0.30))
                        f_kw = get_f(int(fsize * pop))
                        kb = f_kw.getbbox(w_info["shaped"])
                        dxc = (ww - (kb[2] - kb[0])) // 2
                        d.text((cx + dxc, by + dy), w_info["shaped"], font=f_kw, fill=(CYAN[0], CYAN[1], CYAN[2], alpha))
                        ul_w = int(ww * prog)
                        d.rounded_rectangle([cx + (ww - ul_w)//2, by + dy + fsize + 12, cx + (ww + ul_w)//2, by + dy + fsize + 18], radius=3, fill=(CYAN[0], CYAN[1], CYAN[2], alpha))
                    else:
                        d.text((cx, by + dy), w_info["shaped"], font=f_ar, fill=(TEXT_COLOR[0], TEXT_COLOR[1], TEXT_COLOR[2], alpha))
                cx -= 20

        # Outro uses chosen AI-generated logo PNG if available; otherwise custom generated vector scene
        p_build = _ease_out(t_loc / 0.55)
        if sec_idx == 4 and logo_img is not None:
            scale = 0.85 + 0.15 * p_build + 0.015 * math.sin(t_loc * 2.5)
            sz = int(560 * scale)
            resized = logo_img.resize((sz, sz), Image.Resampling.LANCZOS)
            bob = int(math.sin(t_loc * 2.2) * 7)
            frame.alpha_composite(resized, (540 - sz // 2, 1210 - sz // 2 + bob))
        else:
            try:
                scene_fns[cur_idx](d, p_build, t_loc)
            except Exception:
                pass

        if cur_idx > 0 and t_loc < 0.35:
            wp = _ease_out(t_loc / 0.35)
            wy = int(H * (1.0 - wp))
            d.rectangle([0, wy - 90, W, wy + 90], fill=(CYAN[0], CYAN[1], CYAN[2], int(28 * (1.0 - wp))))
            d.rectangle([0, wy - 4, W, wy + 4], fill=(CYAN[0], CYAN[1], CYAN[2], int(210 * (1.0 - wp))))

        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if os.path.exists(audio_mix):
        os.remove(audio_mix)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {err.decode('utf-8', errors='ignore')}")
    return out_mp4
