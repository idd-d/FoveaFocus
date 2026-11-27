"""Shared screenshot, task and record helpers."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image


QWEN3_MIN_PIXELS = 32 * 32
QWEN3_MAX_PIXELS = 8_388_608


def smart_resize(*args, **kwargs):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize as resize
    return resize(*args, **kwargs)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def image_hash(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def px_to_1000(point, size):
    return [point[0] * 1000 / size[0], point[1] * 1000 / size[1]]


def image_item(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def prepare_full_image(image):
    height, width = smart_resize(image.height, image.width, factor=32,
                                 min_pixels=QWEN3_MIN_PIXELS, max_pixels=QWEN3_MAX_PIXELS)
    return image.convert("RGB").resize((width, height))


def point_in_box(point, box):
    """Point-in-box hit test used by the offline evaluators."""
    return point is not None and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def validate_task(task):
    required = {'id', 'image', 'image_hash', 'image_size', 'instruction'}
    if set(task) != required:
        raise ValueError('Only screenshot, ID and original instruction are accepted; GT forbidden')
    if image_hash(task['image']) != task['image_hash']:
        raise ValueError('Screenshot changed')
    with Image.open(task['image']) as image:
        if list(image.size) != task['image_size']:
            raise ValueError('Screenshot dimensions changed')
