"""Dispatch screenshot tasks to idle serving clients and publish progress."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from queue import Queue

from foveafocus.core.common import atomic_json
from foveafocus.data.transport import model_client


def run_batch(out, ids, urls, work, *, per_endpoint=1, smoke=0, timeout=180):
    if not 1 <= len(urls) <= 8 or len(set(urls)) != len(urls):
        raise ValueError('Supply one to eight distinct serving endpoints')
    done, errors = set(), {}

    def status(phase):
        state = dict(phase=phase, completed=len(done), expected=len(ids), errors=errors)
        atomic_json(out / 'status.json', state)
        return state

    with ExitStack() as stack:
        idle = Queue()
        for url in urls:
            for _ in range(per_endpoint):
                idle.put(stack.enter_context(model_client(url, timeout)))

        def execute(sid):
            client = idle.get()
            try:
                work(sid, client)
            finally:
                idle.put(client)

        phases = [('smoke', ids[:smoke]), ('running', ids[smoke:])] if smoke else [('running', ids)]
        with ThreadPoolExecutor(max_workers=len(urls) * per_endpoint) as pool:
            for phase, chunk in phases:
                status(phase)
                jobs = {pool.submit(execute, sid): sid for sid in chunk}
                try:
                    for job in as_completed(jobs):
                        sid = jobs[job]
                        try:
                            job.result()
                            done.add(sid)
                        except Exception as exc:
                            errors[sid] = f'{type(exc).__name__}: {str(exc)[:300]}'
                        if phase == 'smoke' or len(done) % 8 == 0 or errors:
                            status(phase)
                        if phase == 'smoke' or len(done) % 40 == 0:
                            print(phase, len(done), '/', len(ids), 'errors', len(errors), flush=True)
                except BaseException:
                    for job in jobs:
                        job.cancel()
                    raise
                if errors:
                    status('failed')
                    raise RuntimeError(f'{len(errors)} cases failed; inspect {out / "status.json"}')
    return status('complete')
