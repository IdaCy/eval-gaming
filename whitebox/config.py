"""Load release identifiers, model revisions, and experiment inputs."""
from __future__ import annotations

import hashlib
import json
import os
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


def _weight_input(name):
    return (name in ('config.json', 'adapter_config.json') or name.endswith(('.safetensors', '.safetensors.index.json'))
            or name.startswith('pytorch_model') and name.endswith(('.bin', '.bin.index.json')))


def _weight_checksums(repo, revision):
    # Hub LFS files have a SHA-256 digest. Other files have a Git blob ID.
    bundled = json.loads(Path(__file__).with_name('base_model_checksums.json').read_text())
    pin = f'{repo}@{revision}'
    if pin in bundled:
        return bundled[pin]

    # A custom release configuration may pin a model outside the bundled catalogue.
    from huggingface_hub import HfApi, RepoFile
    entries = HfApi().list_repo_tree(repo, revision=revision, recursive=True)
    checksums = {entry.path: entry.lfs.sha256 if entry.lfs else entry.blob_id
                 for entry in entries if isinstance(entry, RepoFile) and _weight_input(Path(entry.path).name)}
    if 'config.json' not in checksums or not any(n.endswith(('.safetensors', '.bin')) for n in checksums):
        raise ValueError(f'No model configuration and weights found at {pin}')
    return checksums


def _check_local_weights(path, repo, revision):
    expected = _weight_checksums(repo, revision)
    pin = f'{repo}@{revision}'
    inputs = {file.name for file in path.iterdir() if _weight_input(file.name)}
    roots = {'model.safetensors', 'model.safetensors.index.json', 'pytorch_model.bin', 'pytorch_model.bin.index.json'}
    if not inputs & roots:
        raise ValueError(f'Missing model weights or shard index for {pin}')

    def verify(name):
        if name not in expected:
            raise ValueError(f'unexpected weight file {name} for {pin}')
        file = path / name
        if not file.is_file():
            raise ValueError(f'missing weight file {name} for {pin}')
        checksum = expected[name]
        with file.open('rb') as stream:
            if len(checksum) == 40:
                # The Git blob header is part of the digest for ordinary Hub files.
                size = os.fstat(stream.fileno()).st_size
                blob = hashlib.sha1(f'blob {size}\0'.encode())
                digest = hashlib.file_digest(stream, lambda: blob)
            else:
                digest = hashlib.file_digest(stream, 'sha256')
        if digest.hexdigest() != checksum:
            raise ValueError(f'{name} does not match {pin}')

    verify('config.json')
    inputs.discard('config.json')
    for index in sorted(name for name in inputs if name.endswith('.index.json')):
        verify(index)
        inputs.remove(index)
        inputs.update(json.loads((path / index).read_text())['weight_map'].values())
    # A repo can publish multiple weight formats. Check the chosen index's shards
    # and any other weights the loader could select from this directory.
    for name in sorted(inputs):
        verify(name)


def model_path(model, release, weights=None):
    spec = release['whitebox']['base_models'][model]
    if weights:
        path = Path(weights)
        if not path.is_dir():
            raise FileNotFoundError(path)
        _check_local_weights(path, spec['repo_id'], spec['revision'])
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=spec['repo_id'], revision=spec['revision']))
