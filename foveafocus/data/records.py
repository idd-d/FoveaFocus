"""Read integrity-checked run records and export offline scores."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from foveafocus.core.common import digest

def read(path):
    """Load a JSON document from ``path``."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked(path):
    row = read(path)
    if row['record_hash'] != digest({k: v for k, v in row.items() if k != 'record_hash'}):
        raise ValueError(f'Invalid record hash: {path}')
    return row


def write_csv(path, rows):
    """Write ``rows`` with a UTF-8 BOM header."""
    path = Path(path)
    with NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='', dir=path.parent, delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)
