from __future__ import annotations
import math
from typing import Any, Callable, Dict
from ..models.base import ModelRequest, TaskType
from ..models.router import ModelRouter
from ..models.validators import extract_code_block, validate_python_draw_code

FALLBACK_CODE = """
import math
def draw_scene(d, p_build, t_local):
    CX, CY = 540, 1210
    WHITE = (255, 255, 255)
    CYAN = (34, 211, 238)
    bob = math.sin(t_local * 2.2) * 8 * p_build
    r = int(110 * max(0.1, p_build))
    d.ellipse([CX - r, CY - r + bob, CX + r, CY + r + bob], outline=WHITE, width=7)
    ir = int(38 * max(0.1, p_build))
    d.ellipse([CX - ir, CY - ir + bob, CX + ir, CY + ir + bob], outline=CYAN, width=6)
"""


def generate_scene_code(router: ModelRouter, shot: Dict[str, Any]) -> str:
    """Generates and validates custom Python vector drawing code for a single shot."""
    prompt = (
        "Write ONLY a pure Python function `def draw_scene(d, p_build, t_local):` using Pillow ImageDraw `d` "
        "(and optional `math` functions). No external imports other than `math`.\n"
        "Strict rules:\n"
        "- Canvas is 1080x1920. Draw ONLY inside centered box CX=540, CY=1210, width<=600, height<=460.\n"
        "- Colors ONLY: WHITE=(255,255,255), CYAN=(34,211,238), DIM=(255,255,255,75), BG=(11,31,63).\n"
        "- Clean minimalist vector line art (width 5-8). Animate entry using `p_build` (0.0..1.0) and subtle motion using `t_local` (seconds).\n"
        "- One clear visual metaphor explaining the sentence even if text is hidden.\n"
        f"- Sentence (Arabic): {shot['text']}\n"
        f"- Visual idea: {shot.get('visual_idea', '')}\n"
        "Return ONLY Python code defining `draw_scene(d, p_build, t_local)`."
    )
    try:
        resp = router.call(ModelRequest(
            task=TaskType.DRAW_CODE,
            prompt=prompt,
            code_validator=validate_python_draw_code,
            max_tokens=1200,
            temperature=0.3,
        ))
        return extract_code_block(resp.text)
    except Exception:
        return FALLBACK_CODE.strip()


def compile_scene_fn(code_str: str) -> Callable[[Any, float, float], None]:
    ns: Dict[str, Any] = {"math": math}
    try:
        exec(compile(code_str, "<scene>", "exec"), ns, ns)
        fn = ns.get("draw_scene")
        if callable(fn):
            return fn
    except Exception:
        pass
    exec(compile(FALLBACK_CODE, "<fallback_scene>", "exec"), ns, ns)
    return ns["draw_scene"]
