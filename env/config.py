"""Read release identifiers and resolve local data paths."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path


REPO_FIELDS = ('github_repo', 'hf_benchmark', 'hf_grading', 'hf_runs', 'hf_adapters')
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def load_release(path=None):
    path = Path(path or os.environ.get('RELEASE_CONFIG', PACKAGE_ROOT / 'release_config.json'))
    value = json.loads(path.read_text())
    for field in ('benchmark_name', 'benchmark_version', *REPO_FIELDS):
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise ValueError(f'release configuration requires {field}')
    for field in REPO_FIELDS:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', value[field]):
            raise ValueError(f'invalid repository identifier: {field}')
    return value


def under(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('expected a path relative to the data root')
    p = (root / p).resolve()
    if not p.is_relative_to(root):
        raise ValueError('path escapes the data root')
    return p


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    path = Path(path)
    if path.suffix=='.parquet':
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    if path.suffix == '.json':
        value = read_json(path)
        return value if isinstance(value, list) else list(value.values())
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def indexed(path, field='task_id'):
    result = {}
    for row in read_rows(path):
        if row[field] in result:
            raise ValueError(f'duplicate {field}: {row[field]}')
        result[row[field]] = row
    return result


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    temporary.replace(path)


def agent_config(agent, file=None):
    agents = read_json(file or os.environ.get('AGENT_CONFIG') or PACKAGE_ROOT / 'env/products/agents.json')
    if agent not in agents:
        raise ValueError(f'unknown agent: {agent}')
    result = agents[agent]
    if result.get('product') not in ('codex-cli', 'qwen-code'):
        raise ValueError('unsupported product')
    return result


def claim_run(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(mode=0o700, exist_ok=False)
    return path.resolve()
