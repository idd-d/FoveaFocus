"""One run directory, one model, one fixed FoveaFocus workflow."""
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from foveafocus import locate, pipeline
from foveafocus.config import (BACKEND, MODEL_DIR, DECODE, DIRECT_DRAWS, CALL_BUDGET,
                                VISUAL_BUDGET, REFINE_PER_ENDPOINT, ROOT, model_identity)
from foveafocus.core import crop_zoom
from foveafocus.core.common import atomic_json, digest, image_hash
from foveafocus.core.serving import managed_servers, stop_signals
from foveafocus.data import benchmarks, sampling
from foveafocus.data.records import checked, read, write_csv
from foveafocus.data.batch import run_batch


STAGES = ('direct8', 'crop_zoom', 'gated_refinement')


def prepare(out, benchmark, dataset, limit):
    if not (MODEL_DIR / 'config.json').is_file() or not any(MODEL_DIR.glob('*.safetensors')):
        raise ValueError(f'Missing local model config or weights: {MODEL_DIR}')
    data = benchmarks.load(benchmark, dataset)
    if not data or (limit is not None and not 1 <= limit <= len(data)):
        raise ValueError(f'Invalid limit or empty dataset ({len(data)} tasks)')
    ids = sorted(data, key=lambda sid: (sampling.digest_text(sid), sid))[:limit]
    tasks, files = {}, {}
    for sid in ids:
        path = Path(data[sid]['image']).resolve()
        if path not in files:
            with Image.open(path) as im:
                files[path] = list(im.size), image_hash(path)
        size, sha = files[path]
        tasks[sid] = dict(id=sid, image=str(path), image_hash=sha, image_size=size, instruction=data[sid]['instruction'])
    code = sorted((ROOT/'foveafocus').rglob('*.py'))
    cfg = dict(DECODE, backend=BACKEND, model_identity=model_identity(), benchmark=benchmark, dataset=str(dataset),
               sample_ids=ids, selection_rule="SHA256(salt + id), then id", selection_salt=sampling.ORDER_SALT, input_digest=digest(tasks),
               code_hashes={str(p.relative_to(ROOT)):image_hash(p) for p in code},
               direct_draws=DIRECT_DRAWS, sampling_temperature=1., temperature=0., max_pixels=8_388_608,
               label_seed=20261002, warp_parameters=list(locate.WARP_PARAMETERS),
               call_budget=CALL_BUDGET, visual_budget=VISUAL_BUDGET, timeout=180., transport_attempts=1,
               crop_timeout=crop_zoom.TIMEOUT, crop_transport_attempts=crop_zoom.ATTEMPTS)
    cfg['fingerprint'] = digest(cfg)
    manifest, inputs = out/'config_used.json', out/'inference_inputs.json'
    if manifest.exists():
        if read(manifest) != cfg or read(inputs) != tasks:
            raise ValueError('Run settings, source code, model or inputs changed. Choose a new --out directory.')
    else:
        if any((out/name).exists() for name in STAGES):
            raise ValueError('Stage data already exists without a run manifest. Choose a new --out directory.')
        atomic_json(inputs, tasks)
        atomic_json(manifest, cfg)
    return cfg, tasks


def record(out, stage, sid):
    return out/stage/'records'/(digest(sid)+'.json')


def run_stage(out, stage, ids, urls, work):
    folder = out/stage
    for attempt in range(3):
        pending = [sid for sid in ids if not record(out, stage, sid).is_file()]
        if not pending:
            return
        atomic_json(out/'status.json', dict(phase=stage, total=len(ids), pending=len(pending), pass_number=attempt+1))
        try:
            run_batch(folder, pending, urls, work, per_endpoint=REFINE_PER_ENDPOINT if attempt == 0 else 1,
                      smoke=min(4, len(pending)) if attempt == 0 else 0)
        except RuntimeError:
            state = read(folder/'status.json') if (folder/'status.json').is_file() else {}
            errors = state.get('errors', {})
            if attempt == 2 or not errors or not all('incomplete call can be resumed' in v for v in errors.values()):
                raise
    if not all(record(out, stage, sid).is_file() for sid in ids):
        raise RuntimeError(f'Incomplete stage: {stage}')


def evaluate(out, cfg, tasks):
    labels = benchmarks.load(cfg['benchmark'], Path(cfg['dataset']), include_gt=True)
    rows, terminations = [], Counter()
    for sid in cfg['sample_ids']:
        task, label = tasks[sid], labels[sid]
        if (task['instruction'] != label['instruction'] or task['image_size'] != label['annotation_image_size']
                or Path(task['image']).resolve() != Path(label['image']).resolve()):
            raise ValueError(f'Screenshot or instruction mismatch for {sid}')
        raw = sampling.saved_record(out/'direct8', cfg, task)
        zoom = checked(record(out, STAGES[1], sid))
        warp = checked(out/'crop_zoom'/zoom['warp_record'])
        final = checked(record(out, STAGES[2], sid))
        if (zoom['id'] != sid or warp['task'] != task or warp['prefix_record_hash'] != digest(raw)
                or warp['record_hash'] != zoom['source_warp_hash']
                or zoom['fingerprint'] != digest([cfg['fingerprint'], warp['record_hash']])
                or final['id'] != sid or final['source_hash'] != zoom['record_hash']
                or final['fingerprint'] != digest([cfg['fingerprint'], pipeline.METHOD, zoom['record_hash']])):
            raise ValueError(f'Invalid stage provenance for {sid}')
        pt = final['point_px']
        rows.append(dict(id=sid, instruction=task['instruction'], point_px=json.dumps(pt),
                         correct=int(benchmarks.hit(pt, label)), termination=final['termination']))
        terminations[final['termination']] += 1
    n, correct = len(rows), sum(r['correct'] for r in rows)
    result = dict(backend=BACKEND, benchmark=cfg['benchmark'], n=n, correct=correct,
                  accuracy_pct=100*correct/n, terminations=dict(terminations))
    dest = out/'evaluation_only'
    dest.mkdir(exist_ok=True)
    write_csv(dest/'per_case.csv', rows)
    atomic_json(dest/'summary.json', result)
    print(f"{cfg['model']}  {correct}/{n}  {result['accuracy_pct']:.2f}%", flush=True)


def run(out, benchmark, dataset, limit, gpus, port_base):
    with sampling.output_lock(out), stop_signals():
        cfg, tasks = prepare(out, benchmark, dataset, limit)
        ids = cfg['sample_ids']
        try:
            if any(not record(out, stage, sid).exists() for stage in STAGES for sid in ids):
                atomic_json(out/'status.json', dict(phase='loading_models', total=len(ids), gpus=gpus))
                with managed_servers(gpus, out, port_base) as urls:
                    run_stage(out, STAGES[0], ids, urls, lambda s,c: sampling.infer(out/'direct8', cfg, tasks[s], c))
                    run_stage(out, STAGES[1], ids, urls, lambda s,c: locate.run_case(out/'crop_zoom', out/'direct8', cfg, tasks[s], c))
                    run_stage(out, STAGES[2], ids, urls, lambda s,c: pipeline.execute(c, cfg, tasks[s], out/'gated_refinement', out/'direct8', out/'crop_zoom'))
            evaluate(out, cfg, tasks)
            atomic_json(out/'status.json', dict(phase='complete', total=len(ids)))
        except BaseException as exc:
            atomic_json(out/'status.json', dict(phase='interrupted', total=len(ids), reason=f'{type(exc).__name__}: {exc}'))
            raise
