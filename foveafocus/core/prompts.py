"""Point requests for the active model and parsing in the shared 0–1000 frame."""
from __future__ import annotations

from typing import Any, Optional, List, Sequence
import json
import math
import re

from foveafocus.config import BACKEND
from foveafocus.core.common import image_item

COMPUTER_USE_SYSTEM = """You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call. If you are not sure about where to click, guess a most likely one.\n\n# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\n* The screen's resolution is {screen_width}x{screen_height}.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. \n* You can only use the left_click action to interact with the computer.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `left_click`: Click the left mouse button with coordinate (x, y).", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=left_click`.", "type": "array"}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


NORMALIZED_SYSTEM = COMPUTER_USE_SYSTEM.replace('{screen_width}', '1000').replace('{screen_height}', '1000')


def point_messages(image, instruction):
    if BACKEND == 'uitars':
        from foveafocus.core.ui_tars import point_prompt
        return [{'role': 'user', 'content': [image_item(image), {'type': 'text', 'text': point_prompt(instruction)}]}]
    if BACKEND == 'gpt':
        from foveafocus.core.gpt import point_messages as gpt_point_messages
        return gpt_point_messages(image, instruction)
    return [{"role": "system", "content": [{"type": "text", "text": NORMALIZED_SYSTEM}]},
            {"role": "user", "content": [image_item(image), {"type": "text", "text": instruction}]}]

def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))

def _safe_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result else None

def _extract_json_value(text: str, starts: Sequence[str]) -> Any:
    """Find and decode the first JSON object/array after one of *starts*."""
    if not text:
        return None
    candidates = [text]
    if "</think>" in text:
        candidates.insert(0, text.rsplit("</think>", 1)[-1])

    decoder = json.JSONDecoder()
    for candidate in candidates:
        for start in starts:
            offset = candidate.find(start)
            while offset >= 0:
                try:
                    value, _ = decoder.raw_decode(candidate[offset:])
                    return value
                except json.JSONDecodeError:
                    offset = candidate.find(start, offset + 1)
    return None

def _normalise_point_values(values: Sequence[Any], strict: bool) -> Optional[List[float]]:
    if len(values) != 2:
        return None
    parsed: List[float] = []
    for value in values:
        if strict and (not isinstance(value, (int, float)) or isinstance(value, bool)):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(number):
            return None
        if strict and not 0.0 <= number <= 1000.0:
            return None
        parsed.append(_clamp(number, 0, 1000))
    return parsed

def parse_point_response(raw_response: str, *, strict: bool = False) -> Optional[List[float]]:
    """Parse a normalized point; strict mode rejects malformed/out-of-range values."""
    if not raw_response:
        return None

    # Qwen sometimes follows the computer-use format even when JSON-only output
    # was requested. Prefer its coordinate field in that case.
    coordinate_match = re.search(
        r"(?:coordinate|coordinates)\s*" r"[\":=]+\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
        raw_response,
        flags=re.IGNORECASE,
    )
    if coordinate_match:
        return _normalise_point_values(
            [float(coordinate_match.group(1)), float(coordinate_match.group(2))], strict
        )

    for key in ("point_2d", "point", "click_point"):
        match = re.search(
            rf"[\"']{re.escape(key)}[\"']\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
            raw_response,
            flags=re.IGNORECASE,
        )
        if match:
            return _normalise_point_values(
                [float(match.group(1)), float(match.group(2))], strict
            )

    data = _extract_json_value(raw_response, ("{",))
    if isinstance(data, dict):
        for key in ("point_2d", "point", "click_point", "coordinate", "coordinates"):
            value = data.get(key)
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                point = _normalise_point_values(value[:2], strict)
                if point is not None:
                    return point
        for key in ("bbox_2d", "bbox", "box"):
            value = data.get(key)
            if isinstance(value, (list, tuple)) and len(value) >= 4:
                values = [_safe_float(x) for x in value[:4]]
                if all(x is not None for x in values):
                    if strict and any(not math.isfinite(x) or not 0.0 <= x <= 1000.0 for x in values):
                        continue
                    return _normalise_point_values(
                        [(values[0] + values[2]) / 2, (values[1] + values[3]) / 2], strict  # type: ignore[operator]
                    )
    return None
