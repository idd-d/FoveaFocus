"""Window geometry and normalized click protocol for 30% crop-and-zoom."""
from __future__ import annotations

import base64
import io
import json
import math
import re

from PIL import Image

from foveafocus.config import BACKEND
from foveafocus.core.common import smart_resize

MIN_PIXELS = 3136
MAX_PIXELS = 12845056
TIMEOUT = 10
ATTEMPTS = 2

# The tool text occupies a separate content block in the reference system message.
CROP_ZOOM_TOOLS = (
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user"
    " query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type"
    "\": \"function\", \"function\": {\"name\": \"computer_use\", \"description\": \"Use a mouse and keyboard to in"
    "teract with a computer, and take screenshots.\\n* This is an interface to a desktop GUI. You do not"
    " have access to a terminal or applications menu. You must click on desktop icons to start applicat"
    "ions.\\n* Some applications may take time to start or process actions, so you may need to wait and "
    "take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a"
    " window doesn't open, try wait and taking another screenshot.\\n* The screen's resolution is 1000x1"
    "000.\\n* Whenever you intend to move the cursor to click on an element like an icon, you should con"
    "sult a screenshot to determine the coordinates of the element before moving the cursor.\\n* If you "
    "tried clicking on a program or link but it failed to load, even after waiting, try adjusting your "
    "cursor position so that the tip of the cursor visually falls on the element that you want to click"
    ".\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the el"
    "ement. Don't click boxes on their edges unless asked.\", \"parameters\": {\"properties\": {\"action\": {\""
    "description\": \"The action to perform. The available actions are:\\n* `key`: Performs key down press"
    "es on the arguments passed in order, then performs key releases in reverse order.\\n* `type`: Type "
    "a string of text on the keyboard.\\n* `mouse_move`: Move the cursor to a specified (x, y) pixel coo"
    "rdinate on the screen.\\n* `left_click`: Click the left mouse button.\\n* `left_click_drag`: Click a"
    "nd drag the cursor to a specified (x, y) pixel coordinate on the screen.\\n* `right_click`: Click t"
    "he right mouse button.\\n* `middle_click`: Click the middle mouse button.\\n* `double_click`: Double"
    "-click the left mouse button.\\n* `scroll`: Performs a scroll of the mouse scroll wheel.\\n* `wait`:"
    " Wait specified seconds for the change to happen.\\n* `terminate`: Terminate the current task and r"
    "eport its completion status.\", \"enum\": [\"key\", \"type\", \"mouse_move\", \"left_click\", \"left_click_dra"
    "g\", \"right_click\", \"middle_click\", \"double_click\", \"scroll\", \"wait\", \"terminate\"], \"type\": \"string"
    "\"}, \"keys\": {\"description\": \"Required only by `action=key`.\", \"type\": \"array\"}, \"text\": {\"descript"
    "ion\": \"Required only by `action=type`.\", \"type\": \"string\"}, \"coordinate\": {\"description\": \"(x, y):"
    " The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse "
    "to. Required only by `action=mouse_move` and `action=left_click_drag`.\", \"type\": \"array\"}, \"pixels"
    "\": {\"description\": \"The amount of scrolling to perform. Positive values scroll up, negative values"
    " scroll down. Required only by `action=scroll`.\", \"type\": \"number\"}, \"time\": {\"description\": \"The "
    "seconds to wait. Required only by `action=wait`.\", \"type\": \"number\"}, \"status\": {\"description\": \"T"
    "he status of the task. Required only by `action=terminate`.\", \"type\": \"string\", \"enum\": [\"success\""
    ", \"failure\"]}}, \"required\": [\"action\"], \"type\": \"object\"}}}\n</tools>\n\nFor each function call, retu"
    "rn a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_c"
    "all>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
)
COORD_NOTE = (' Coordinate-interface convention: the tool coordinate must be a two-number '
              '[x,y] point normalized to 0..1000 separately along image width and height. '
              'Return the normal computer_use tool call, not image pixel coordinates.')


def viewport_size(size):
    height, width = smart_resize(size[1], size[0], min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return width, height


def crop_region(center, size, ratio):
    """Return the fixed-size window, translated back inside the viewport."""
    width, height = size
    x, y = min(center[0], width), min(center[1], height)
    crop_w, crop_h = float(width * ratio), float(height * ratio)
    left, top = x - crop_w / 2, y - crop_h / 2
    right, bottom = left + crop_w, top + crop_h
    if left < 0:
        right -= left
        left = 0
    if right > width:
        left -= right - width
        right = width
    if top < 0:
        bottom -= top
        top = 0
    if bottom > height:
        top -= bottom - height
        bottom = height
    left, top = max(0, left), max(0, top)
    return left, top, right - left, bottom - top


def crop_and_upsample(box, image):
    width, height = image.size
    left, top, w, h = box
    left, top = max(0, left), max(0, top)
    w, h = min(w, width - left), min(h, height - top)
    if w <= 0 or h <= 0:
        raise ValueError('Empty crop window')
    cropped = image.crop((left, top, left + w, top + h))
    zoom = min(width / w, height / h)
    upsampled = cropped.resize((round(w * zoom), round(h * zoom)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    upsampled.save(buffer, format='PNG')
    return buffer.getvalue(), zoom


def zoom_messages(png, instruction):
    data = base64.b64encode(png).decode('ascii')
    if BACKEND == 'uitars':
        from foveafocus.core.ui_tars import point_prompt
        return [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}},
            {'type': 'text', 'text': point_prompt(instruction)}]}]
    if BACKEND == 'gpt':
        from foveafocus.core.gpt import zoom_messages as gpt_zoom_messages
        return gpt_zoom_messages(png, instruction)
    prompt = (f'For this zoomed-in screenshot, identify the precise point that best matches '
              f'the instruction: "{instruction}". ' + COORD_NOTE)
    return [{'role': 'system', 'content': [
                {'type': 'text', 'text': 'You are a helpful assistant.'},
                {'type': 'text', 'text': CROP_ZOOM_TOOLS}]},
            {'role': 'user', 'content': [
                {'type': 'image_url', 'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS,
                 'image_url': {'url': 'data:image/png;base64,' + data}},
                {'type': 'text', 'text': prompt}]}]


def parse_click(raw, display_size):
    """Convert a single normalized tool response to upsampled-image pixels."""
    matches = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', raw or '', re.S)
    if len(matches) != 1:
        return None
    try:
        values = json.loads(matches[0])['arguments']['coordinate']
    except (TypeError, ValueError, KeyError):
        return None
    if (not isinstance(values, list) or len(values) != 2 or
            not all(isinstance(v, (int, float)) and not isinstance(v, bool) and
                    math.isfinite(v) and 0 <= v <= 1000 for v in values)):
        return None
    return [p * size / 1000 for p, size in zip(values, display_size)]


def project_click(click, box, zoom, size):
    """Map an upsampled click back to the viewport and clamp in viewport pixels."""
    left, top, w, h = box
    zoomed_w, zoomed_h = w * zoom, h * zoom
    x, y = round(click[0]), round(click[1])
    if not (0 <= x < zoomed_w and 0 <= y < zoomed_h):
        x = max(0, min(zoomed_w - 1, x))
        y = max(0, min(zoomed_h - 1, y))
    return [round(max(0, min(left + x / zoom, size[0] - 1))),
            round(max(0, min(top + y / zoom, size[1] - 1)))]


def project_viewport(point, original_size, size):
    if point is None:
        return None
    return [float(p) * dim / viewport for p, dim, viewport in zip(point, original_size, size)]
