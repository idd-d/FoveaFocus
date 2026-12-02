"""Coordinate-only GPT / OpenRouter interface in the shared 0–1000 frame."""
from __future__ import annotations

import base64
import json

from foveafocus.core.common import image_item

SYSTEM = (
    'Locate the user-requested GUI element in the screenshot. Reply only with one JSON object '
    'containing integer fields x and y, with no explanation. Choose a single point inside the target, '
    'preferably near its center. Normalize x and y independently to 0 through 999 over '
    'the entire screenshot, measured from the left and the top respectively. '
    'If uncertain, give your best estimate.'
)

POINT_SCHEMA = {
    'type': 'json_schema',
    'json_schema': {
        'name': 'click_point',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {'x': {'type': 'integer'}, 'y': {'type': 'integer'}},
            'required': ['x', 'y'],
            'additionalProperties': False,
        },
    },
}


def point_prompt(instruction):
    """RegionFocus-style grounding instruction for full-screen / warped views."""
    return f'Output the most relevant point in the image corresponding to the instruction "{instruction}" with grounding.'


def zoom_prompt(instruction):
    """RegionFocus-style grounding instruction for zoomed-in crop views."""
    return f'For this zoomed-in screenshot, identify the precise point that best matches the instruction: "{instruction}". '


def point_messages(image, instruction, *, zoomed=False, detail='high'):
    """Build OpenAI-compatible chat messages for single-point grounding."""
    item = image_item(image)
    item['image_url']['detail'] = detail
    text = zoom_prompt(instruction) if zoomed else point_prompt(instruction)
    return [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': [item, {'type': 'text', 'text': text}]},
    ]


def zoom_messages(png_bytes, instruction, *, detail='high'):
    """Build OpenAI-compatible chat messages for PNG bytes from crop_zoom."""
    encoded = base64.b64encode(png_bytes).decode('ascii')
    item = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + encoded, 'detail': detail}}
    return [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': [item, {'type': 'text', 'text': zoom_prompt(instruction)}]},
    ]


def selection_response_format(allowed_ids):
    """Wrap FoveaFocus candidate selection schema for OpenAI strict structured outputs."""
    from foveafocus.core import selection

    return {
        'type': 'json_schema',
        'json_schema': {
            'name': 'select_candidate',
            'strict': True,
            'schema': selection.schema(allowed_ids),
        },
    }


def parse_point(raw):
    """Accept the final complete JSON object with integer x and y in 0..999."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.endswith('```'):
        text = text[:-3].rstrip()
    decoder = json.JSONDecoder()
    for start in reversed([i for i, ch in enumerate(text) if ch == '{']):
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if (
            not text[end:].strip()
            and isinstance(obj, dict)
            and set(obj) == {'x', 'y'}
            and all(type(v) is int for v in obj.values())
            and 0 <= obj['x'] <= 999
            and 0 <= obj['y'] <= 999
        ):
            return [float(obj['x']), float(obj['y'])]
    return None


def canonical_point(raw):
    """Convert a parsed GPT JSON point to the canonical computer_use tool-call string."""
    point = parse_point(raw)
    if point is None:
        return ''
    return '<tool_call>\n' + json.dumps({
        'name': 'computer_use',
        'arguments': {'action': 'left_click', 'coordinate': point},
    }) + '\n</tool_call>'
