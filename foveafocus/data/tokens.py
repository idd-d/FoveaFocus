"""Serialize creation of local tokenizers shared by refinement workers."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock

_LOCK = Lock()


@lru_cache(maxsize=2)
def _cached_tokenizer(path):
    if not path.is_dir():
        raise ValueError(f'Tokenizer directory does not exist: {path}')
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)


def load_tokenizer(path):
    with _LOCK:
        return _cached_tokenizer(Path(path).expanduser().resolve())
