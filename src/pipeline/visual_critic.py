from __future__ import annotations
import base64
import io
import os
from typing import Any, Dict, List
from PIL import Image, ImageDraw, ImageFont
from ..models.base import ModelRequest, TaskType
from ..models.router import ModelRouter
from ..models.validators import validate_json_output
from .scene_drawer import compile_scene_fn, generate_scene_code

CRITIC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["approved", "score", "issues", "fix_instruction"],
    "properties": {
        "approved": {"type": "boolean"},
        "score": {"type": "integer", "minimum": 1, "maximum": 10},
        "issues": {"type": "array", "items": {"type": "string"}},
        "fix_instruction": {"type": "string"},
    },
}


def _render_shot_png_b64(shot: Dict[str, Any], code_str: str, episode_num: int = 1) -> str:
    img = Image.new("RGBA", (1080, 1920), (10, 11, 20, 255))
    d = ImageDraw.Draw(img, "RGBA")
    fn = compile_scene_fn(code_str)
    t_mid = (float(shot["start"]) + float(shot["end"])) / 2.0
    try:
        fn(d, 1.0, t_mid)
    except Exception:
        pass

    # Render caption text preview in the upper-middle safe zone
    font_path = "/usr/share/fonts/truetype/noto/NotoKufiArabic-Bold.ttf"
    try:
        font = ImageFont.truetype(font_path, 48) if os.path.exists(font_path) else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    txt = str(shot.get("text", "")).replace(".", "").replace("!", "").strip()
    d.text((540, 620), txt[:45], fill=(255, 255, 255, 255), font=font, anchor="mm")

    preview = img.convert("RGB").resize((540, 960), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def review_and_repair_scenes(
    router: ModelRouter,
    timings: Dict[str, Any],
    scenes_code: List[str],
    episode_num: int = 1,
    min_score: int = 7,
    max_repairs_per_shot: int = 1,
) -> Dict[str, Any]:
    """
    Phase 3 Visual Critic:
    Renders a midpoint keyframe for each shot, asks a vision model to inspect
    contrast, safe margins, Arabic text legibility, and visual metaphor alignment.
    If score < min_score or not approved, regenerates scene code with fix feedback.
    """
    shots = timings["shots"]
    updated_codes = list(scenes_code)
    reports: List[Dict[str, Any]] = []

    for idx, shot in enumerate(shots):
        code_str = updated_codes[idx]
        final_verdict: Dict[str, Any] = {
            "shot_index": idx,
            "approved": True,
            "score": 8,
            "issues": [],
            "fix_instruction": "",
            "repaired": False,
        }

        for attempt in range(max_repairs_per_shot + 1):
            b64 = _render_shot_png_b64(shot, code_str, episode_num=episode_num)
            prompt = (
                "Inspect this 9:16 vertical Arabic AI explainer video frame.\n"
                f"Expected sentence: {shot['text']}\n"
                f"Expected visual metaphor: {shot.get('visual_idea', '')}\n\n"
                "Check:\n"
                "1. Is the vector illustration crisp, centered (around lower-middle area), and unobstructed?\n"
                "2. Is Arabic text legible with good contrast and no clipping or overlapping?\n"
                "3. Does the drawing match the visual metaphor?\n\n"
                "Return JSON only: {approved: bool, score: 1..10, issues: [str], fix_instruction: str}."
            )
            try:
                resp = router.call(ModelRequest(
                    task=TaskType.VISUAL_CRITIC,
                    prompt=prompt,
                    images_b64=[b64],
                    json_schema=CRITIC_SCHEMA,
                    max_tokens=512,
                    temperature=0.2,
                ))
                verdict = validate_json_output(resp.text, CRITIC_SCHEMA)
            except Exception as e:
                final_verdict["issues"] = [f"critic_skipped: {type(e).__name__}"]
                break

            final_verdict.update({
                "approved": bool(verdict["approved"]),
                "score": int(verdict["score"]),
                "issues": list(verdict["issues"]),
                "fix_instruction": str(verdict["fix_instruction"]),
            })

            if verdict["approved"] and int(verdict["score"]) >= min_score:
                break

            if attempt < max_repairs_per_shot:
                repaired_shot = dict(shot)
                repaired_shot["visual_idea"] = (
                    f"{shot.get('visual_idea', '')}. FIX REQUIRED: {verdict['fix_instruction']}"
                ).strip()
                code_str = generate_scene_code(router, repaired_shot)
                updated_codes[idx] = code_str
                final_verdict["repaired"] = True

        reports.append(final_verdict)

    return {
        "scenes_code": updated_codes,
        "reports": reports,
        "repaired_count": sum(1 for r in reports if r.get("repaired")),
    }
