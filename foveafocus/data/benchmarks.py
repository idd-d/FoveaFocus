"""Inference fields and offline scoring for the two paper benchmarks."""
from pathlib import Path
import math

from foveafocus.core.common import point_in_box
import json
from foveafocus.data.records import read


def _id(value):
    if not isinstance(value, str) or not value:
        raise ValueError('Annotation id must be a non-empty string')
    return value


def _size(value):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) is not int or v <= 0 for v in value)):
        raise ValueError('Annotation image size must be two positive integers')
    return list(value)


def load_screenspot_pro(annotations, images, include_gt=False):
    """Load annotation IDs; ground truth is attached only when requested."""
    paths = sorted(Path(annotations).glob('*.json'))
    if not paths:
        raise ValueError(f'No annotation JSON files: {annotations}')
    data, duplicates = {}, []
    for path in paths:
        rows = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(rows, list):
            raise ValueError(f'Expected annotation rows: {path}')
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f'Invalid annotation row: {path}')
            sid = _id(row.get('id'))
            if sid in data:
                duplicates.append(sid)
                continue
            name, instruction = row.get('img_filename'), row.get('instruction')
            if (not isinstance(name, str) or not name or Path(name).is_absolute()
                    or '..' in Path(name).parts or not isinstance(instruction, str)):
                raise ValueError(f'Invalid annotation identity: {sid}')
            sample = {'id': sid, 'image': str(Path(images) / name),
                      'image_name': name, 'instruction': instruction}
            if include_gt:
                size, box = _size(row.get('img_size')), row.get('bbox')
                if (not isinstance(box, list) or len(box) != 4
                        or any(isinstance(v, bool) or not isinstance(v, (int, float))
                               or not math.isfinite(v) for v in box)
                        or box[0] > box[2] or box[1] > box[3]):
                    raise ValueError(f'Invalid annotation box: {sid}')
                sample.update(gt_bbox_px_xyxy=list(box), annotation_image_size=size)
            data[sid] = sample
    return data, duplicates


def load(benchmark, root, *, include_gt=False):
    if benchmark == 'screenspot-pro':
        rows, duplicates = load_screenspot_pro(root / 'annotations', root / 'images', include_gt)
        if duplicates:
            raise ValueError(f'Duplicate ScreenSpot-Pro IDs: {duplicates[:3]}')
        return rows
    if benchmark != 'osworld-g':
        raise ValueError(f'Unknown benchmark: {benchmark}')
    data = {}
    seen = set()
    for r in read(root / 'benchmark/OSWorld-G_refined.json'):
        sid, kind = r['id'], r['box_type']
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError(f'Invalid or duplicate OSWorld-G ID: {sid}')
        seen.add(sid)
        if kind == 'refusal':
            continue
        name = Path(r['image_path'])
        if kind not in ('bbox', 'polygon') or name.is_absolute() or '..' in name.parts:
            raise ValueError(f'Invalid OSWorld-G task: {sid}')
        sample = dict(id=sid, image=str(root / 'benchmark/images' / name), instruction=r['instruction'])
        if include_gt:
            coords = r['box_coordinates']
            if (not all(type(v) in (int, float) and math.isfinite(v) for v in coords)
                    or (kind == 'bbox' and (len(coords) != 4 or min(coords[2:]) < 0))
                    or (kind == 'polygon' and (len(coords) < 6 or len(coords) % 2))):
                raise ValueError(f'Invalid OSWorld-G target: {sid}')
            sample['annotation_image_size'] = r['image_size']
            if kind == 'bbox':
                x,y,w,h = coords
                sample['gt_bbox_px_xyxy'] = [x,y,x+w,y+h]
            else:
                sample['gt_polygon_px'] = coords
        data[sid] = sample
    return data


def hit(point, label):
    if point is None:
        return False
    if 'gt_bbox_px_xyxy' in label:
        return point_in_box(point, label['gt_bbox_px_xyxy'])
    # OSWorld-G ray crossing in original screen pixels.
    coords = label['gt_polygon_px']
    x,y = point
    inside = False
    x0,y0 = coords[-2:]
    for x1,y1 in zip(coords[::2],coords[1::2]):
        if (y1 > y) != (y0 > y) and x < (x0-x1)*(y-y1)/(y0-y1)+x1:
            inside = not inside
        x0,y0 = x1,y1
    return inside
