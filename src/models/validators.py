from __future__ import annotations
import ast
import json
import re
from typing import Any, Dict, Optional
import jsonschema
from .errors import InvalidOutputError


def extract_json_block(text: str) -> str:
    raw = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", raw)
    if m2:
        return m2.group(1).strip()
    return raw


def validate_json_output(text: str, schema: Dict[str, Any]) -> Any:
    cleaned = extract_json_block(text)
    if not cleaned:
        raise InvalidOutputError("Empty response when JSON was expected")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise InvalidOutputError(f"Malformed JSON output: {e}") from e
    try:
        jsonschema.validate(instance=parsed, schema=schema)
    except jsonschema.ValidationError as e:
        raise InvalidOutputError(f"JSON schema validation failed: {e.message}") from e
    return parsed


def extract_code_block(text: str) -> str:
    raw = (text or "").strip()
    m = re.search(r"```(?:python|py)?\s*([\s\S]*?)```", raw)
    if m:
        return m.group(1).strip()
    return raw


def validate_python_draw_code(code_text: str, required_fn: str = "draw_scene") -> None:
    """Checks Python syntax, safety, and runs a dry-run execution against a dummy canvas."""
    code = extract_code_block(code_text)
    if not code:
        raise InvalidOutputError("Empty drawing code output")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise InvalidOutputError(f"SyntaxError in generated code: {e}") from e

    # Block dangerous imports/calls
    forbidden = {"subprocess", "shutil", "socket", "os"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    raise InvalidOutputError(f"Forbidden import in draw code: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden:
                raise InvalidOutputError(f"Forbidden import in draw code: {node.module}")

    ns: Dict[str, Any] = {}
    try:
        exec(compile(tree, "<generated_draw>", "exec"), ns, ns)
    except Exception as e:
        raise InvalidOutputError(f"Execution error loading generated code: {e}") from e

    fn = ns.get(required_fn)
    if not callable(fn):
        raise InvalidOutputError(f"Missing callable '{required_fn}' in generated code")

    # Dry-run execution test on a real PIL ImageDraw
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (1080, 1920), (11, 31, 63, 255))
        draw = ImageDraw.Draw(img, "RGBA")
        fn(draw, 1.0, 0.5)
    except Exception as e:
        raise InvalidOutputError(f"Dry-run failed for '{required_fn}': {e}") from e
