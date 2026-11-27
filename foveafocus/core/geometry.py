"""Clustering, crop geometry, candidate labelling and contact-sheet pixels."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont
from scipy.cluster.hierarchy import fcluster, linkage
import math
import numpy as np
import random
from foveafocus.core.common import QWEN3_MAX_PIXELS, digest, prepare_full_image, px_to_1000


TASK_KEYS = {"id", "image", "image_size", "image_hash", "instruction", "candidates"}

CANDIDATE_KEYS = {"element_id", "point_px", "crop_px_xyxy"}

def validate_selection_task(task):
    if set(task) != TASK_KEYS:
        raise ValueError("Unexpected inference fields; GT and correctness labels are forbidden")
    ids = set()
    w, h = task["image_size"]
    for c in task["candidates"]:
        if set(c) != CANDIDATE_KEYS or c["element_id"] in ids:
            raise ValueError("Unexpected candidate metadata or duplicate ID")
        ids.add(c["element_id"])
        x, y = c["point_px"]
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < w and 0 <= y < h):
            raise ValueError("Invalid original-pixel candidate")
        left, top, right, bottom = c["crop_px_xyxy"]
        if not (0 <= left <= x < right <= w and 0 <= top <= y < bottom <= h):
            raise ValueError("Candidate is outside its recorded original crop")
    if not ids:
        raise ValueError("Empty candidate pool")

def fixed_crop(point, size, radius=32):
    """Integer original-image xyxy; radius is per-axis 0..1000 units."""
    w, h = size
    rx, ry = w * radius / 1000, h * radius / 1000
    # Only the VIEW center is clamped. The baseline point itself is never
    # silently changed, including if a malformed prediction lies off-screen.
    cx, cy = max(0, min(w - 1, point[0])), max(0, min(h - 1, point[1]))
    return [max(0, math.floor(cx - rx)), max(0, math.floor(cy - ry)),
            min(w, math.ceil(cx + rx)), min(h, math.ceil(cy + ry))]

def largest_cluster(predictions, size, threshold=10.0):
    """No GT: predictions are {source, point_px}, in original pixels."""
    valid = [p for p in predictions if p['point_px'] is not None]
    if not valid:
        return None, []
    points = np.asarray([px_to_1000(p['point_px'], size) for p in valid])
    labels = fcluster(linkage(points, method='complete'), threshold, criterion='distance') if len(valid)>1 else [1]
    groups = []
    for label in sorted(set(labels)):
        idxs = [i for i, value in enumerate(labels) if value==label]
        center = points[idxs].mean(axis=0).tolist()
        groups.append({'count':len(idxs), 'center_norm1000':center,
                       'center_px':[center[0]*size[0]/1000, center[1]*size[1]/1000],
                       'source_names':[valid[i]['source'] for i in idxs]})
    # All clusters eligible, even n<3. Stable geometric tiebreak; never GT.
    groups.sort(key=lambda g:(-g['count'], *g['center_norm1000']))
    return groups[0]['center_px'], groups

def label_candidates(task,crop_results,cfg):
    candidates=[]
    for cluster in task['clusters']:
        r=crop_results[cluster['crop_key']]
        if r['point_px'] is not None:
            candidates.append({'point_px':r['point_px'],'cluster_rank':cluster['rank'],
                               'crop_key':cluster['crop_key']})
    fallback=candidates[0]['point_px'] if candidates else task['largest_center_px']
    random.Random(digest([cfg['label_seed'],task['id'],task['n']])).shuffle(candidates)
    for i,c in enumerate(candidates,1):
        c['element_id']=f'C{i:02d}'
    return candidates,fallback

def render_compact(task):
    """Arrange unmarked 15% crops, with their click locations mapped into the sheet."""
    validate_selection_task(task)
    shown = task["candidates"]
    side, fraction = 1024, .15
    with Image.open(task["image"]) as original:
        source = original.convert("RGB")
    if list(source.size) != task["image_size"]:
        raise ValueError("Screenshot dimensions changed")
    columns = math.ceil(math.sqrt(len(shown)))
    rows = math.ceil(len(shown) / columns)
    prepared = []
    for candidate in shown:
        box = fixed_crop(candidate["point_px"], source.size, fraction * 500)
        local = source.crop(tuple(box))
        scale = min((side - 16) / local.width, (side - 44) / local.height)
        size = [max(1, round(local.width * scale)), max(1, round(local.height * scale))]
        local = local.resize(size, Image.Resampling.LANCZOS)
        prepared.append((candidate, box, local))
    tile_height = max(item[2].height for item in prepared) + 44
    sheet = Image.new("RGB", (columns * side, rows * tile_height), "#202020")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    tiles, centers = [], []
    for index, (candidate, box, local) in enumerate(prepared):
        column, row = index % columns, index // columns
        ox = column * side + (side - local.width) // 2
        oy = row * tile_height + 32 + (tile_height - 40 - local.height) // 2
        sheet.paste(local, (ox, oy))
        draw.text((column * side + 8, row * tile_height + 4),
                  candidate["element_id"], font=font, fill="white")
        px, py = candidate["point_px"]
        cx, cy = (px - box[0]) / (box[2] - box[0]), (py - box[1]) / (box[3] - box[1])
        center = [ox + cx * local.width, oy + cy * local.height]
        centers.append({"element_id": candidate["element_id"], "point_display_px": center})
        tiles.append({"element_id": candidate["element_id"], "crop_px_xyxy": box,
                      "tile_origin_display_px": [ox, oy], "tile_crop_display_wh": list(local.size),
                      "point_crop1000": [cx * 1000, cy * 1000], "center_grid_px": center,
                      "crop_to_sheet_scale_xy": [local.width / (box[2] - box[0]),
                                                  local.height / (box[3] - box[1])]})
    compose_size = list(sheet.size)
    view = prepare_full_image(sheet)
    sx, sy = view.width / compose_size[0], view.height / compose_size[1]
    for row in centers:
        x, y = row["point_display_px"]
        row["point_display_px"] = [x * sx, y * sy]
    transforms = {"renderer": "compact_explicit_upscale_v2", "tiles": tiles,
                  "grid_original_size": list(sheet.size), "compose_input_size": compose_size,
                  "compose_offsets_display_px": [0, 0], "compose_to_input_scale_xy": [sx, sy],
                  "final_display_size": list(view.size), "marker_centers_display": centers,
                  "crop_fraction": fraction, "markers": False, "global_context": False,
                  "unmarked_reference": False, "max_image_pixels": QWEN3_MAX_PIXELS,
                  "aspect_preserving_crop_resize": True}
    return view, transforms
