"""Mouse-tip marker, selection prompt and candidate ID parser."""
from __future__ import annotations

from PIL import ImageDraw
import json
from foveafocus.core.geometry import render_compact


SELECT_INSTRUCTION = """Choose ONE of the listed existing executable click points for the original GUI instruction.
Check target identity (including the requested panel or object) and whether the exact mouse-cursor
TIP is inside the target's clickable region. IDs, order and previous judgments are not
correctness evidence. Some candidates can overlap or the arrow body can cover a small element.
Choose the candidate point that best matches the instruction, even if none is perfect.
You MUST select a listed candidate ID. No abstention or keep action is available.
Do not generate or adjust coordinates. Return JSON only, exactly:
{"decision":"select","element_id":"<one listed ID>"}.
"""

def draw_cursor(image, centers):
    """Small white/black pointer; click hotspot is the upper-left pointed tip."""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    for cx, cy in centers:
        x, y = int(cx), int(cy)
        polygon = [(x, y), (x, y + 16), (x + 4, y + 12), (x + 8, y + 20),
                   (x + 11, y + 18), (x + 7, y + 11), (x + 13, y + 11)]
        draw.polygon(polygon, fill="white", outline="black", width=1)
    return result

def render(task):
    # Identical crop geometry, resize, padding and candidate order; only marker changes.
    view, transforms = render_compact(task)
    tips = [r["point_display_px"] for r in transforms["marker_centers_display"]]
    ids = [c["element_id"] for c in task["candidates"]]
    view = draw_cursor(view, tips)
    transforms.update(markers=True, marker_type="white_mouse_pointer_black_outline",
        marker_extent_display_px=[13, 20], marker_hotspot="upper_left_pointed_tip",
        marker_tip_display_px=tips,
        marker_draw_tip_display_px=[[int(x), int(y)] for x, y in tips],
        labels=ids, marker_labels=False, candidate_label_location="tile_header_only",
        coordinate_rounding="int(x), int(y) for marker drawing only")
    prompt = (f"Original GUI instruction: {task['instruction']}\n"
        "This single image is a contact sheet of 15% local crops from the same screenshot. "
        "ONLY the tile headers identify candidates. Each tile contains one added white "
        "mouse-arrow marker with a black outline. There are no labels beside the markers. "
        "The executable click point is the UPPER-LEFT POINTED TIP of the added mouse arrow, "
        "not its center, body, tail or the tile-header text. Inspect the target at that tip "
        "and its surroundings.\n"
        f"Available candidate IDs: {', '.join(ids)}\n" + SELECT_INSTRUCTION)
    return view, transforms, prompt

def schema(allowed):
    return {"type": "object", "properties": {
        "decision": {"type": "string", "enum": ["select"]},
        "element_id": {"type": "string", "enum": list(allowed)}},
        "required": ["decision", "element_id"], "additionalProperties": False}

def parse_choice(raw, allowed):
    try:
        obj = json.loads(raw.strip())
    except (ValueError, TypeError, AttributeError):
        return None, "parse_failure"
    if not isinstance(obj, dict) or set(obj) != {"decision", "element_id"}:
        return None, "invalid_schema"
    if obj["decision"] != "select":
        return None, "invalid_decision"
    if not isinstance(obj["element_id"], str) or obj["element_id"] not in allowed:
        return None, "invalid_id"
    return obj["element_id"], "selected"
