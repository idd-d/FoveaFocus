"""Per-cluster density warp and one 30% local prediction."""
from __future__ import annotations

import io
import math
from PIL import Image

from foveafocus.config import DIRECT_DRAWS, WARP_KIND
from foveafocus.core import crop_zoom, selection
from foveafocus.core.common import atomic_json, digest, image_item, validate_task
from foveafocus.core.geometry import label_candidates, largest_cluster
from foveafocus.core.prompts import point_messages, parse_point_response
from foveafocus.core.views import build_view, inverse_point
from foveafocus.data.records import checked, read
from foveafocus.data.sampling import saved_record
from foveafocus.data.transport import make_sender

WARP_PARAMETERS = (24., .16)

def generate_warp(out, task, cfg, client, raw, groups, mode, original, folder):
    path = folder / 'result.json'
    prefix_hash = digest(raw)
    stamp = digest([cfg['fingerprint'], mode, task, groups, prefix_hash])
    if path.exists():
        row = checked(path)
        if row['fingerprint'] != stamp:
            raise ValueError('Warp checkpoint has a different Direct8 input')
        return row
    send = make_sender(client, cfg)
    branches, calls, specs = [], [], []
    records = {}
    for rank, group in enumerate(groups, 1):
        directory = folder / f'cluster{rank:02d}'
        image, meta = build_view(original, 'density_warp', 0, task['id'], 8388608,
                                 [group['center_px']], density_parameters=WARP_PARAMETERS)
        call = send(point_messages(image, task['instruction']),
                    {'stage': 'cluster_warp'}, directory)
        norm = parse_point_response(call['raw'], strict=True)
        point = inverse_point(norm, meta)
        transform = directory / 'transforms.json'
        atomic_json(transform, meta)
        records[str(rank)] = dict(point_px=point)
        specs.append(dict(rank=rank, crop_key=str(rank)))
        branches.append(dict(rank=rank, focus_px=group['center_px'], point_warp_norm1000=norm,
                             point_px=point, transform_path=str(transform.relative_to(out))))
        calls.append(call)
    labeled, _ = label_candidates(dict(id=task['id'], n=8, clusters=specs, largest_center_px=None), records, cfg)
    row = dict(fingerprint=stamp, id=task['id'], method=mode, task=task, prefix_record_hash=prefix_hash,
               clusters=groups, branches=branches, candidates=labeled, calls=calls)
    row['record_hash'] = digest(row)
    atomic_json(path, row)
    return row


def refine(task, cfg, client, point, box, viewport, folder):
    path = folder / 'result.json'
    stamp = digest([cfg['fingerprint'], task, box, viewport.size])
    if path.exists():
        row = checked(path)
        if row['fingerprint'] != stamp:
            raise ValueError('Stale shared crop-and-zoom checkpoint')
        return row
    png, zoom = crop_zoom.crop_and_upsample(box, viewport)
    with Image.open(io.BytesIO(png)) as shown:
        shown_size = list(shown.size)
    layout = list(viewport.size)
    size = task['image_size']
    response = make_sender(client, {**cfg, 'transport_attempts': cfg['crop_transport_attempts']})(
        crop_zoom.zoom_messages(png, task['instruction']),
        {'stage': 'zoom', 'timeout': cfg['crop_timeout']}, folder / 'window1')
    click = crop_zoom.parse_click(response['raw'], shown_size)
    in_viewport = crop_zoom.project_click(click, box, zoom, layout) if click is not None else None
    projected = crop_zoom.project_viewport(in_viewport, size, layout)
    left, top, width, height = box
    xyxy = [left, top, left + width, top + height]
    equivalent = [v * size[i % 2] / layout[i % 2] for i, v in enumerate(xyxy)]
    geometry = dict(crop_px_xyxy=[round(v) for v in equivalent], crop_original_float_equivalent_xyxy=equivalent,
                    crop_viewport_float_xyxy=xyxy, crop_viewport_pil_xyxy=[round(v) for v in xyxy],
                    display_size=shown_size, viewport_size=layout, zoom_xy=[zoom, zoom], ratio=[.3, .3],
                    point_viewport_px=in_viewport, point_px=projected,
                    reason='valid' if projected is not None else 'parse_failure')
    row = dict(fingerprint=stamp, center_px=point, box=xyxy, point_px=projected, geometry=geometry, call=response)
    row['record_hash'] = digest(row)
    atomic_json(path, row)
    return row


def pick(task, cfg, client, pool, fallback, folder):
    if not pool:
        return fallback, None, 'no_valid_warp_candidates', None
    if len(pool) == 1:
        return pool[0]['point_px'], pool[0]['element_id'], 'single_candidate', None
    payload = {**task, 'candidates': pool}
    image, transforms, prompt = selection.render(payload)
    ids = [c['element_id'] for c in pool]
    call = make_sender(client, cfg)([{'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_item(image)]}],
        {'stage': 'final', 'max_tokens': 512, 'extra_body': {'structured_outputs': {'json': selection.schema(ids)}}}, folder)
    label, reason = selection.parse_choice(call['raw'], ids)
    selected = label or ids[0]
    atomic_json(folder / 'transforms.json', transforms)
    return next(c['point_px'] for c in pool if c['element_id'] == selected), selected, reason, call


def valid_candidate(point, box, size):
    return point is not None and all(math.isfinite(v) and 0 <= box[i] <= v < box[i + 2] <= size[i]
                                     for i, v in enumerate(point))


def run_case(out, direct_out, cfg, task, client):
    validate_task(task)
    sid, size = task['id'], task['image_size']
    key = digest(sid)
    raw = saved_record(direct_out, cfg, task)
    _, groups = largest_cluster(raw['draws'], size, 10.)
    first = raw['draws'][0]['point_px']
    mode = WARP_KIND
    path = out / 'records' / (key + '.json')
    warp_path = out / 'model_inputs' / key / 'warp' / 'result.json'
    with Image.open(task['image']) as handle:
        original = handle.copy()
    size_v = crop_zoom.viewport_size(size)
    viewport = original.resize(size_v, Image.Resampling.BICUBIC)
    warp = generate_warp(out, task, cfg, client, raw, groups, mode, original.convert('RGB'), warp_path.parent)
    stamp = digest([cfg['fingerprint'], warp['record_hash']])
    if path.is_file():
        if checked(path)['fingerprint'] != stamp:
            raise ValueError('Crop checkpoint belongs to another run')
        return
    shared = {}
    points = {}
    for branch in warp['branches']:
        rank = branch['rank']
        meta = read(out / branch['transform_path'])
        point = inverse_point(branch['point_warp_norm1000'], meta)
        if (meta['point_count'] != 1 or (meta['strength'], meta['bandwidth']) != WARP_PARAMETERS
                or point != branch['point_px'] or branch['focus_px'] != groups[rank - 1]['center_px']):
            raise ValueError('Saved warp or inverse coordinate does not match its cluster')
        points[rank] = point

    pool, steps = [], []
    calls = list(warp['calls'])
    for cand in warp['candidates']:
        p, rank = cand['point_px'], cand['cluster_rank']
        if p != points[rank]:
            raise ValueError('Warp candidate differs from its recorded branch')
        center = [round(x * v / dim) for x, v, dim in zip(p, size_v, size)]
        box = crop_zoom.crop_region(center, size_v, .30)
        box_key = digest([box, size_v])
        folder = out / 'model_inputs' / key / 'zoom' / box_key
        if box_key not in shared:
            shared[box_key] = refine(task, cfg, client, p, box, viewport, folder)
        r = shared[box_key]
        ok = valid_candidate(r['point_px'], r['geometry']['crop_px_xyxy'], size)
        pool.append(dict(element_id=cand['element_id'], point_px=r['point_px'] if ok else p, crop_px_xyxy=[0, 0, *size]))
        steps.append(dict(cluster_rank=rank, warp_point_px=p, crop_viewport=r['box'],
                          crop_receipt=str((folder / 'result.json').relative_to(out)), refined_point_px=r['point_px'],
                          accepted=ok))
        calls.append(r['call'])

    selected, label, reason, call = pick(task, cfg, client, pool, first,
                                         out / 'model_inputs' / key / 'selection' / digest(pool))
    if call:
        calls.append(call)
    row = dict(id=sid, method=mode, fingerprint=stamp, source_warp_hash=warp['record_hash'],
               warp_record=str(warp_path.relative_to(out)), clusters=len(groups),
               point_px=selected, selected_id=label, decision=reason, candidates=pool, steps=steps, calls=calls)
    atomic_json(path, {**row, 'record_hash': digest(row)})
