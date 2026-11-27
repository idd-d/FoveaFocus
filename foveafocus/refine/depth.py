"""Refinement depth: a consistency gate, then 40 percent and 16 percent crops.

Every task takes this one path. If the eight Direct clicks agree (spread at most
10 normalised units) and the crop-and-zoom click barely moved from its warped
prediction (offset at most 0.05 of the crop), the local click is accepted
immediately. Otherwise each candidate is re-localised in a 40 percent window and
then a 16 percent window, and the contact sheet picks the winner.
"""
from __future__ import annotations

import math

from foveafocus.refine.engine import (
    BudgetExhausted, candidate, executable, local_fallback,
)

SPREAD_LIMIT = 10.0
OFFSET_LIMIT = 0.05


def run(rt, base):
    initial = pools(rt.task, base)
    history = pools(rt.task, base, history=True)
    if not initial:
        return local_fallback(rt, [], base, 'empty_pool')

    def add(parent, point, level):
        created = candidate('Z' + str(len(history)), point, rt.task['image_size'],
                            'depth' + str(level), parent['element_id'], parent['weight'])
        if created:
            if getattr(rt, 'views', None):
                created['source_view_id'] = rt.views[-1]['id']
            history.append(created)
        return created or parent

    reason = 'completed'
    active = list(initial)
    try:
        if gate_passes(rt, base, initial):
            top = largest_branch(base)
            largest = next(c for c in initial if c['cluster_rank'] == top['rank'])
            return rt.done(initial, largest['element_id'], 'consistency_early_stop')

        for level in (1, 2):
            updated = []
            for index, item in enumerate(active):
                try:
                    updated.append(add(item, rt.crop_predict(item['point_px'], .4 ** level,
                                                             'depth' + str(level)), level))
                except BudgetExhausted:
                    active = updated + active[index:]
                    raise
            active = updated
        selected = rt.choose(active, 'final')
    except BudgetExhausted as exc:
        reason = str(exc)
        result = local_fallback(rt, active, base, reason)
        result['history_candidates'] = history
        return result
    result = rt.done(active, selected, reason)
    result['history_candidates'] = history
    return result


def largest_branch(base):
    """The eligible branch with the smallest rank, i.e. the largest cluster."""
    return min((b for b in base['branches'] if b.get('candidate_eligible', True)),
               key=lambda b: b['rank'])


def gate_passes(rt, base, initial):
    """Record the gate statistics and report whether the click can be accepted."""
    raw = [d['point_px'] for d in base['draws'] if d['point_px'] is not None]
    width, height = rt.task['image_size']
    spread = max((math.hypot((a[0] - b[0]) * 1000 / width, (a[1] - b[1]) * 1000 / height)
                  for a in raw for b in raw), default=float('inf'))

    top = largest_branch(base)
    largest = next(c for c in initial if c['cluster_rank'] == top['rank'])
    centre, point = top['center_px'], largest['point_px']
    box = top['window']['crop_px_xyxy']
    offset = math.hypot((point[0] - centre[0]) / (box[2] - box[0]),
                        (point[1] - centre[1]) / (box[3] - box[1]))
    rt.events.append(dict(action='consistency_gate', spread_norm1000=spread,
                          center_offset_fraction=offset))
    return spread <= SPREAD_LIMIT and offset <= OFFSET_LIMIT


def pools(task, base, history=False):
    """Candidate pool from the saved crop-and-zoom output, plus the raw draws."""
    result = []
    branches = {b['rank']: b for b in base['branches']}
    for saved in base['candidate_provenance']:
        branch = branches[saved['cluster_rank']]
        if branch.get('candidate_eligible', True):
            item = candidate(saved['element_id'], branch['point_px'], task['image_size'],
                             'zoom', 'G' + str(branch['rank']), branch['group']['count'])
            if item:
                item['source_view'] = branch['window']
                item['cluster_rank'] = branch['rank']
            result.append(item)
    if history:
        for index, draw in enumerate(base['draws']):
            result.append(candidate('D' + str(index + 1), draw['point_px'],
                                    task['image_size'], 'direct'))
        for index, group in enumerate(base['clusters']):
            result.append(candidate('G' + str(index + 1), group['center_px'],
                                    task['image_size'], 'center', weight=group['count']))
    return executable(result)
