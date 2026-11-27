"""Validate same-run upstream records and perform consistency-gated refinement."""
from foveafocus.config import WARP_KIND
from foveafocus.core.common import atomic_json, digest, validate_task
from foveafocus.core.geometry import largest_cluster
from foveafocus.data.records import checked
from foveafocus.data.sampling import saved_record
from foveafocus.refine import depth
from foveafocus.refine.engine import Runtime

METHOD = 'foveafocus'


def saved_zoom_input(zoom, draws, groups, local_results):
    branches, labels = [], []
    for item, step in zip(zoom['candidates'], zoom['steps']):
        receipt = checked(local_results / step['crop_receipt'])
        rank = step['cluster_rank']
        if (receipt['point_px'] != step['refined_point_px'] or receipt['box'] != step['crop_viewport']
                or (step['accepted'] and item['point_px'] != receipt['point_px'])):
            raise ValueError('Crop-and-zoom receipt does not match the branch')
        branches.append(dict(rank=rank, group=groups[rank - 1], candidate_eligible=step['accepted'],
                             center_px=step['warp_point_px'], point_px=item['point_px'], window=receipt['geometry']))
        labels.append(dict(element_id=item['element_id'], cluster_rank=rank))
    return dict(draws=draws, clusters=groups, branches=branches, candidate_provenance=labels,
                fallback_selection={'point_px': zoom['point_px'], 'selected_id': zoom['selected_id']})


def execute(client, cfg, task, out, direct_out, locate_out):
    validate_task(task)
    key = digest(task['id'])
    zoom = checked(locate_out / 'records' / (key + '.json'))
    raw = saved_record(direct_out, cfg, task)
    warp = checked(locate_out / zoom['warp_record'])
    _, groups = largest_cluster(raw['draws'], task['image_size'], 10.)
    if (zoom['id'] != task['id'] or zoom['method'] != WARP_KIND or warp['task'] != task
            or warp['prefix_record_hash'] != digest(raw) or warp['clusters'] != groups
            or warp['record_hash'] != zoom['source_warp_hash']
            or warp['fingerprint'] != digest([cfg['fingerprint'], WARP_KIND, task, groups, digest(raw)])
            or zoom['fingerprint'] != digest([cfg['fingerprint'], warp['record_hash']])
            or len(zoom['steps']) != len(zoom['candidates'])):
        raise ValueError(f'Mismatched upstream records for {task["id"]}')
    path = out / 'records' / (key + '.json')
    stamp = digest([cfg['fingerprint'], METHOD, zoom['record_hash']])
    if path.exists():
        if checked(path)['fingerprint'] != stamp:
            raise ValueError('Final checkpoint belongs to another run')
        return
    rt = Runtime(task, cfg, client, out / 'model_inputs' / key)
    result = depth.run(rt, saved_zoom_input(zoom, raw['draws'], groups, locate_out))
    result.update(id=task['id'], method=METHOD, fingerprint=stamp, source_hash=zoom['record_hash'])
    atomic_json(path, {**result, 'record_hash': digest(result)})
