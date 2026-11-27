"""Launch and clean up the vLLM services for the selected FoveaFocus backend."""
from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import time
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx

from foveafocus.config import MODEL_DIR, MODEL_NAME, ROOT
from foveafocus.core.common import atomic_json


def service_command(port):
    executable = os.environ.get('FOVEAFOCUS_VLLM', str(Path(sys.executable).with_name('vllm')))
    return [executable, 'serve', str(MODEL_DIR), '--served-model-name', MODEL_NAME,
            '--host', '127.0.0.1', '--port', str(port), '--max-model-len', '65536',
            '--gpu-memory-utilization', '.75', '--max-num-seqs', '2', '--generation-config', 'auto',
            '--limit-mm-per-prompt', '{"image":2}',
            '--mm-processor-kwargs', '{"min_pixels":3136,"max_pixels":12845056}',
            '--max-num-batched-tokens', '2048']


@contextmanager
def stop_signals():
    def stop(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')

    sigs = (signal.SIGINT, signal.SIGTERM)
    previous = {s: signal.signal(s, stop) for s in sigs}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def managed_servers(gpus, out, port_base):
    if not gpus or len(set(gpus)) != len(gpus) or not set(gpus) <= set(range(8)):
        raise ValueError('Supply distinct GPU indices from 0 to 7')
    startup_timeout = float(os.environ.get('FOVEAFOCUS_STARTUP_TIMEOUT', '900'))
    if not 0 < startup_timeout < float('inf'):
        raise ValueError('FOVEAFOCUS_STARTUP_TIMEOUT must be a positive number of seconds')
    out.mkdir(parents=True, exist_ok=True)
    lock_dir = Path(os.environ.get('FOVEAFOCUS_GPU_LOCK_DIR', Path(tempfile.gettempdir()) / f'foveafocus-gpu-locks-{os.getuid()}'))
    lock_dir.mkdir(parents=True, exist_ok=True)
    owned, urls, services = [], [], []
    with ExitStack() as stack:
        for gpu in sorted(gpus):
            lock = stack.enter_context((lock_dir / f'gpu{gpu}.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                       '--format=csv,noheader,nounits'], text=True)
        used = {int(g): int(m) for g, m in (line.split(',') for line in raw.splitlines())}
        if any(used.get(gpu, 999999) >= 1000 for gpu in gpus):
            raise RuntimeError('A requested GPU is occupied')
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1',
               'NO_PROXY': '127.0.0.1,localhost', 'no_proxy': '127.0.0.1,localhost'}
        try:
            for gpu in gpus:
                port = port_base + gpu
                command = service_command(port)
                # Each engine allocates additional TCP ports after VLLM_PORT.
                # Adjacent HTTP ports are fine; adjacent internal bases race on startup.
                internal_base = port_base + gpu * 64
                local = {'CUDA_VISIBLE_DEVICES': str(gpu), 'VLLM_PORT': str(20000 + internal_base),
                         'MASTER_PORT': str(22000 + internal_base)}
                with (out / f'service{gpu}.log').open('a') as log:
                    proc = subprocess.Popen(command, cwd=ROOT, env={**env, **local},
                                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                owned.append(proc)
                urls.append(f'http://127.0.0.1:{port}/v1')
                services.append(dict(gpu=gpu, port=port, pid=proc.pid, command=command, env=local))
            atomic_json(out / 'services_owned.json', services)
            with httpx.Client(timeout=1, trust_env=False) as http:
                deadline = time.monotonic() + startup_timeout
                while time.monotonic() < deadline:
                    if any(p.poll() is not None for p in owned):
                        raise RuntimeError('An owned vLLM process failed during startup')
                    try:
                        if all(http.get(u.removesuffix('/v1') + '/health').status_code == 200 for u in urls):
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(2)
                else:
                    raise TimeoutError('Model readiness timed out')
            yield urls
        finally:
            for proc in owned:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            for proc in owned:
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
