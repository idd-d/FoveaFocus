"""Paths and decoding settings for the recorded density workflow."""
from __future__ import annotations

import os
from pathlib import Path

from foveafocus.backends import MODEL_NAMES
from foveafocus.core.common import image_hash

ROOT = Path(__file__).resolve().parents[1]
BACKEND = os.environ.get('FOVEAFOCUS_BACKEND', 'qwen3')
if BACKEND not in MODEL_NAMES:
    raise ValueError(f"Unknown FOVEAFOCUS_BACKEND {BACKEND!r}. Choose {', '.join(MODEL_NAMES)}.")
MODEL_NAME = os.environ.get('FOVEAFOCUS_MODEL_NAME', MODEL_NAMES[BACKEND]) if BACKEND == 'gpt' else MODEL_NAMES[BACKEND]
MODEL_DIR = Path(os.environ.get('FOVEAFOCUS_MODEL_DIR', ROOT.parent / 'models' / MODEL_NAME)).expanduser().resolve()
if BACKEND == 'uitars':
    from foveafocus.core.ui_tars import STRIDE as VISUAL_STRIDE
else:
    VISUAL_STRIDE = 32
BASE_SEED = 3407
DIRECT_DRAWS = 8
WARP_KIND = 'density_warp'
DECODE = dict(model=MODEL_NAME, seed=BASE_SEED, top_p=.8, top_k=20,
              presence_penalty=1.5, repetition_penalty=1., max_tokens=1024)
CALL_BUDGET = 16
VISUAL_BUDGET = 64000
REFINE_PER_ENDPOINT = 2


def model_identity():
    """Identify the local checkpoint used by this run."""
    return {'path': str(MODEL_DIR),
            'config_sha256': {p.name: image_hash(p) for p in MODEL_DIR.glob('*.json') if p.is_file()},
            'weight_files': {p.name: {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                             for p in MODEL_DIR.glob('*.safetensors')}}
