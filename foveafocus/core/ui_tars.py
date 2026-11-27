"""Coordinate-only UI-TARS-1.5 interface. No returned action is executed."""
from __future__ import annotations

import json
import re

STRIDE = 28
MIN_PIXELS = 3136
MAX_PIXELS = 12845056

PAIR = re.compile(r'(?:<point>|\(|\[)\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*(?:</point>|\)|\])')
BOX = re.compile(r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')


def rendered_wh(wh, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize

    h,w=smart_resize(wh[1],wh[0],factor=STRIDE,min_pixels=min_pixels,max_pixels=max_pixels)
    return w,h


def box_values(raw):
    raw=raw.rsplit('Action:',1)[-1]
    box=BOX.search(raw)
    if box:
        return list(map(float,box.groups()))
    match=re.search(r'<\|box_start\|>(.*?)<\|box_end\|>',raw,flags=re.S)
    if match:
        pairs=PAIR.findall(match[1])
        if len(pairs)==2:
            return [float(v) for p in pairs for v in p]
    return None


def norm1000(raw, wh, bbox=False, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    box=box_values(raw)
    if bbox:
        values=box
    elif box:
        values=[(box[i]+box[i+2])/2 for i in range(2)]
    else:
        pairs=PAIR.findall(raw.rsplit('Action:',1)[-1])
        values=list(map(float,pairs[0])) if len(pairs)==1 else None
    if values is None:
        return None
    w,h=rendered_wh(wh,min_pixels,max_pixels)
    if any(not 0<=v<=(w,h)[i%2] for i,v in enumerate(values)):
        return None
    return [v*1000/(w,h)[i%2] for i,v in enumerate(values)]


def point_prompt(instruction):
    return f'Output only the coordinate of one point in your response. What element matches the following task: {instruction}'


def canonical_point(raw, wh, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    point=norm1000(raw,wh,min_pixels=min_pixels,max_pixels=max_pixels)
    if point is None:
        return ''
    return '<tool_call>\n'+json.dumps({'name':'computer_use','arguments':{'action':'left_click','coordinate':point}})+'\n</tool_call>'
