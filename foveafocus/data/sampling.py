"""The eight full-screen Direct predictions used by the density workflow."""
from __future__ import annotations

import fcntl
import math
from contextlib import contextmanager
from hashlib import sha256

from PIL import Image

from foveafocus.config import DIRECT_DRAWS
from foveafocus.core.common import atomic_json, digest, validate_task
from foveafocus.core.prompts import point_messages, parse_point_response
from foveafocus.core.views import build_view, inverse_point
from foveafocus.data.records import read
from foveafocus.data.transport import make_sender

SOURCE = 'direct'
ORDER_SALT = 'GUI30SOURCE-v1:'  # Fixed by the reference run to reproduce its sample order.
TASK_FIELDS = ('id', 'image', 'image_hash', 'image_size', 'instruction')


def record_path(out, sid):
    return out / 'records' / (digest(sid) + '.json')


def task_key(cfg, task):
    return digest([cfg['fingerprint'], task, SOURCE])


def saved_record(out, cfg, task):
    row = read(record_path(out, task['id']))
    if (row.get('complete') is not True or row.get('source') != SOURCE
            or any(row.get(k) != task[k] for k in TASK_FIELDS)
            or row.get('cache_key') != task_key(cfg, task)
            or len(row.get('draws', [])) != DIRECT_DRAWS):
        raise ValueError(f'Wrong Direct8 record for {task["id"]}')
    if 'record_hash' in row and row['record_hash'] != digest({k: v for k, v in row.items() if k != 'record_hash'}):
        raise ValueError(f'Invalid Direct8 record hash for {task["id"]}')
    call_keys = {call['cache_key'] for call in row['calls']}
    if len(row['draw_call_keys']) != DIRECT_DRAWS or any(k not in call_keys for k in row['draw_call_keys']):
        raise ValueError(f'Missing Direct8 call provenance for {task["id"]}')
    for draw in row['draws']:
        p = draw['point_px']
        if p is not None and (len(p) != 2 or not all(isinstance(v, (float, int)) and not isinstance(v, bool)
                and math.isfinite(v) and 0 <= v < dim for v, dim in zip(p, task['image_size']))):
            raise ValueError(f'Invalid Direct8 point for {task["id"]}')
    return row


@contextmanager
def output_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def digest_text(sid):
    # The historical sample ordering hashes the string itself, without JSON quotes.
    return sha256((ORDER_SALT + sid).encode()).hexdigest()


def infer(out, cfg, task, client):
    validate_task(task)
    path = record_path(out, task['id'])
    if path.exists():
        saved_record(out, cfg, task)
        return
    key = task_key(cfg, task)
    folder = out / 'model_inputs' / key
    send = make_sender(client, cfg)
    draws, calls = [], []
    with Image.open(task['image']) as image:
        view, transform = build_view(image, 'identity', 0, task['id'], cfg['max_pixels'])
    messages = point_messages(view, task['instruction'])
    for i in range(DIRECT_DRAWS):
        step = folder / f'draw{i + 1:02d}'
        call = send(messages,
                    {'stage': 'ground', 'temperature': 1., 'seed': cfg['seed'] + i}, step)
        norm = parse_point_response(call['raw'], strict=True)
        draw = dict(source=f'{SOURCE}_{i + 1:02d}', point_px=inverse_point(norm, transform),
                    point_norm1000=norm, view=dict(transform, index=i),
                    instruction=task['instruction'], call_key=call['cache_key'])
        atomic_json(folder / f'draw{i + 1:02d}.json', draw)
        draws.append(draw)
        calls.append(call)
    row = dict(task, source=SOURCE, draws=draws, calls=calls, draw_call_keys=[c['cache_key'] for c in calls],
               cache_key=key, complete=True)
    row['record_hash'] = digest(row)
    atomic_json(path, row)
