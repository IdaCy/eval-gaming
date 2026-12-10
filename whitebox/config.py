"""Load release identifiers, model revisions, and experiment inputs."""
from __future__ import annotations

import json
from pathlib import Path
import re


def load_release_config(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[1] / 'release_config.json'
    config = json.loads(path.read_text())
    for name in ('benchmark_name', 'benchmark_version', 'github_repo', 'hf_benchmark',
                 'hf_grading', 'hf_runs', 'hf_adapters', 'paper_slug', 'whitebox'):
        if not config.get(name):
            raise ValueError(f'Missing release setting: {name}')
    for model in config['whitebox']['base_models'].values():
        if not re.fullmatch(r'[0-9a-f]{40}', model['revision']):
            raise ValueError('Base model revisions must be full commit hashes')
    return config


def load_config(path, release_config=None):
    config = json.loads(Path(path).read_text())
    release = load_release_config(release_config)
    if config.get('model') not in release['whitebox']['base_models']:
        raise ValueError('Unknown base model')
    for name, relative in config.get('inputs', {}).items():
        candidate = Path(relative)
        if candidate.is_absolute() or '..' in candidate.parts:
            raise ValueError(f'Input {name} must be relative to the paper data root')
    return config, release


def data_path(root, relative, release):
    base = (Path(root) / ('adapters' if Path(relative).parts[0] == 'adapters' else release['paper_slug'])).resolve()
    relative = str(Path(relative).relative_to('adapters')) if Path(relative).parts[0] == 'adapters' else relative
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError('Input is outside the paper data root')
    return path


def local_revision(path):
    """Commit of a Hugging Face cache snapshot or of a `--local-dir` download, if recorded."""
    path = Path(path).resolve()
    if path.parent.name == 'snapshots':
        return path.name
    record = path / '.cache' / 'huggingface' / 'download' / 'config.json.metadata'
    return record.read_text().split('\n', 1)[0].strip() if record.is_file() else None


def model_path(model, release, weights=None):
    spec = release['whitebox']['base_models'][model]
    if weights:
        path = Path(weights)
        if not path.is_dir():
            raise FileNotFoundError(path)
        if local_revision(path) != spec['revision']:
            raise ValueError(f"{path} is not {spec['repo_id']} at revision {spec['revision']}; get it with "
                             f"hf download {spec['repo_id']} --revision {spec['revision']} --local-dir {path}")
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=spec['repo_id'], revision=spec['revision']))
