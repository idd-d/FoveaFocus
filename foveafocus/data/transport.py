"""Checkpointed OpenAI-compatible inference shared by all stages."""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx
from openai import OpenAI
from PIL import Image

from foveafocus.config import BACKEND, MODEL_NAME
from foveafocus.core.common import atomic_json, digest, image_hash


def model_client(url, timeout=180):
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Expected HTTP(S) model endpoint without embedded credentials')
    key = os.environ.get('FOVEAFOCUS_API_KEY') or 'EMPTY'
    return OpenAI(base_url=url, api_key=key, max_retries=0, timeout=timeout,
                  http_client=httpx.Client(trust_env=False, timeout=timeout))


def make_sender(client, cfg):
    """Cache valid HTTP responses and count actual generation attempts."""
    if cfg['model'] != MODEL_NAME:
        raise ValueError(f"Request model {cfg['model']!r} does not match the active backend ({MODEL_NAME})")
    if callable(getattr(client, 'with_options', None)) and getattr(client, 'max_retries', None) != 0:
        client = client.with_options(max_retries=0)

    def send(messages, params, folder):
        folder = Path(folder)
        params = dict(params)
        stage = params.pop('stage', folder.name)
        extra = {'top_k': cfg['top_k'], 'repetition_penalty': cfg['repetition_penalty'],
                 **params.pop('extra_body', {})}
        request = {'model': cfg['model'], 'temperature': 0., 'top_p': cfg['top_p'],
                   'presence_penalty': cfg['presence_penalty'], 'max_tokens': cfg['max_tokens'],
                   'seed': cfg['seed'], 'timeout': cfg.get('timeout', 180), **params,
                   'extra_body': extra}
        if request['model'] != cfg['model']:
            raise ValueError('Model changed')

        logged, pictures, payloads = copy.deepcopy(messages), [], []
        for message in logged:
            content = message.get('content')
            if not isinstance(content, list):
                continue
            for item in content:
                if item.get('type') != 'image_url':
                    continue
                url = item['image_url']['url']
                if not url.startswith('data:image/'):
                    raise ValueError('Expected embedded screenshot image data')
                data = base64.b64decode(url.split(',', 1)[1])
                path = folder / f'image{len(pictures) + 1}.png'
                with Image.open(io.BytesIO(data)) as image:
                    size = list(image.size)
                pictures.append({'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(), 'size': size})
                payloads.append((path, data))
                item['image_url']['url'] = str(path)

        key = digest([cfg['fingerprint'], str(folder.resolve()), stage, logged, pictures, request])
        metadata = dict(stage=stage, messages=logged, parameters=request, images=pictures, cache_key=key)
        input_path, response_path = folder / 'input.json', folder / 'response.json'
        if input_path.exists() and json.loads(input_path.read_text()) != metadata:
            raise ValueError('Stale input cache; choose a new output directory')
        if response_path.exists() and not input_path.exists():
            raise ValueError('Response has no original request metadata')
        folder.mkdir(parents=True, exist_ok=True)
        for (path, data), picture in zip(payloads, pictures):
            if not path.exists():
                temporary = path.with_suffix('.png.tmp')
                temporary.write_bytes(data)
                temporary.replace(path)
            elif image_hash(path) != picture['sha256']:
                raise ValueError('Cached screenshot pixels changed')
        if not input_path.exists():
            atomic_json(input_path, metadata)
        if response_path.exists():
            row = json.loads(response_path.read_text())
            if row['cache_key'] != key or row.get('response_integrity') != digest(
                    {k: v for k, v in row.items() if k != 'response_integrity'}):
                raise ValueError('Invalid or stale response cache')
            return {**row, 'cache_hit': True, 'new_network_calls': 0}

        history_path = folder / 'attempts.json'
        history = json.loads(history_path.read_text()) if history_path.exists() else {'cache_key': key, 'attempts': []}
        if history['cache_key'] != key:
            raise ValueError('Stale attempt history')
        limit = cfg['transport_attempts']
        if type(limit) is not int or limit < 1:
            raise ValueError('Invalid transport_attempts')
        last_error = None
        for attempt in range(1, limit + 1):
            start = time.monotonic()
            try:
                response = client.chat.completions.create(messages=messages, **request)
                choice = response.choices[0]
            except Exception as exc:
                last_error = exc
                history['attempts'].append({'error_type': type(exc).__name__, 'seconds': time.monotonic() - start})
                atomic_json(history_path, history)
                if isinstance(exc, (TypeError, ValueError)) or getattr(exc, 'status_code', None) in (400, 401, 403, 404, 422):
                    break
                continue
            history['attempts'].append({'status': 'success', 'seconds': time.monotonic() - start})
            atomic_json(history_path, history)
            usage = response.usage.model_dump() if response.usage else None
            raw = choice.message.content or ''
            native = {}
            if BACKEND == 'uitars':
                from foveafocus.core.ui_tars import canonical_point
                native['native_raw'] = raw
                if stage in ('ground', 'cluster_warp', 'zoom', 'depth1', 'depth2') and len(pictures) == 1:
                    raw = canonical_point(raw, pictures[0]['size'])
            elif BACKEND == 'gpt':
                from foveafocus.core.gpt import canonical_point
                native['native_raw'] = raw
                if stage in ('ground', 'cluster_warp', 'zoom', 'depth1', 'depth2') and len(pictures) == 1:
                    raw = canonical_point(raw)
            row = dict(stage=stage, raw=raw, **native, usage=usage, finish_reason=choice.finish_reason,
                       seconds=sum(a['seconds'] for a in history['attempts']), network_calls=len(history['attempts']),
                       cache_key=key, error_types=[a['error_type'] for a in history['attempts'] if 'error_type' in a],
                       image_sizes=[p['size'] for p in pictures], input_json=str(input_path), current_run_network_calls=attempt)
            details = (usage or {}).get('prompt_tokens_details') or {}
            if details.get('cached_tokens') is not None:
                row['cached_prompt_tokens'] = details['cached_tokens']
            if hasattr(response, 'model_dump'):
                row['response'] = response.model_dump(mode='json')
            row['response_integrity'] = digest(row)
            atomic_json(response_path, row)
            (folder / 'transport_failure.json').unlink(missing_ok=True)
            return {**row, 'cache_hit': False, 'new_network_calls': attempt}
        atomic_json(folder / 'transport_failure.json', {**history, 'new_network_calls': attempt})
        raise RuntimeError(f'{stage} request failed; incomplete call can be resumed') from last_error

    return send
