"""Restore the bytes of pinned npm packages that the dataset publishes as zeros.

A few machine files hold two npm packages whose licence does not allow redistribution. The dataset publishes
those files with the content bytes of the packages replaced by zeros; names, sizes, modes, times and every
other byte are unchanged. env/refill.json lists, for each such file, the byte ranges in its uncompressed tar
stream with the offset in the file each range holds (a range of zeros the archive stores as a hole is not
listed), which pinned npm tarball (or which file inside it) fills the ranges, and the sha256 of the original
uncompressed tar stream. The runner downloads the tarballs from registry.npmjs.org once, checks them against
the lockfile integrity, writes the bytes back while it unpacks an archive or prepares an image layer, and
accepts the result only if it hashes to the original. Files that are not listed are never touched.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import gzip
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

from .assets import AccessError, cli
from .config import PACKAGE_ROOT, file_sha256, read_json, under

MANIFEST = PACKAGE_ROOT / 'env/refill.json'
USER_AGENT = 'deploy-vs-eval-runner'
_manifest = None


class RefillError(AccessError):
    """A listed machine file could not be restored; the message says what to do."""


def manifest():
    global _manifest
    if _manifest is None:
        _manifest = read_json(MANIFEST)
    return _manifest


def archive_entry(record):
    """The refill entry of a published archive, or None for an archive that is published whole."""
    return next((entry for entry in manifest()['archives'] if entry['sha256'] == record.get('sha256')), None)


def layer_entry(digest):
    return next((entry for entry in manifest()['layers'] if entry['digest'] == digest), None)


def published(part):
    """The blob the dataset holds for an image part: the part itself, or the stripped form of a listed layer."""
    entry = layer_entry(part['digest'])
    if entry is None:
        return part
    return {'digest': entry['stripped']['digest'], 'size': entry['stripped']['bytes']}


def label(package):
    return f"{package['name']}@{package['version']}"


def intact(path, package):
    algorithm, expected = package['integrity'].split('-', 1)
    digest = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return Path(path).stat().st_size == package['bytes'] and base64.b64encode(digest.digest()).decode() == expected


def download(package, path, task):
    partial = path.with_name(path.name + '.partial')
    request = urllib.request.Request(package['url'], headers={'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=300) as response, partial.open('wb') as output:
            shutil.copyfileobj(response, output, 8 << 20)
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise RefillError(f"{task} needs {label(package)} from {package['url']}, which could not be downloaded "
                          f'({error}); check the network and run again') from None
    if not intact(partial, package):
        partial.unlink()
        raise RefillError(f"the download of {label(package)} from {package['url']} does not match the lockfile "
                          'integrity; run again, and report it if it happens again')
    partial.replace(path)


def tarball(root, key, task, offline):
    """The pinned npm tarball in DATA_ROOT/npm, downloaded once and checked against the lockfile integrity."""
    package = manifest()['packages'][key]
    directory = Path(root) / 'npm'
    path = directory / package['url'].rsplit('/', 1)[1]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            if offline:
                raise RefillError(f'{task} needs {label(package)}, which the dataset does not include; run once without '
                                  f'--offline to download it from registry.npmjs.org, or put {path.name} into {directory}')
            download(package, path, task)
        if not intact(path, package):
            raise RefillError(f'{path} is not {label(package)} as pinned by the lockfile integrity; delete it and run again')
    return path


def complete(path, member):
    return path.is_file() and path.stat().st_size == member['bytes'] and file_sha256(path) == member['sha256']


def package_files(archive, wanted):
    """Unpack the wanted files of an npm tarball next to it; each must match the released file."""
    directory = archive.with_name(archive.name.removesuffix('.tgz'))
    paths = {name: under(directory, name) for name in wanted}
    missing = {name for name, member in wanted.items() if not complete(paths[name], member)}
    if missing:
        with tarfile.open(archive, 'r:gz') as source:
            for item in source:
                if item.name in missing and item.isfile():
                    target = paths[item.name]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    partial = target.with_name(target.name + '.partial')
                    with source.extractfile(item) as stream, partial.open('wb') as output:
                        shutil.copyfileobj(stream, output, 8 << 20)
                    partial.replace(target)
    for name, member in wanted.items():
        if not complete(paths[name], member):
            raise RefillError(f'{name} in {archive.name} differs from the file the released machine file holds; '
                              f'delete {directory} and run again')
    return paths


def sources(root, entry, offline):
    """Local files holding the bytes to restore, keyed by (package, file); file None is the tarball itself."""
    wanted = {}
    for member in entry['members']:
        source = member['source']
        wanted.setdefault(source['package'], {})[source.get('file')] = member
    result = {}
    for key, files in wanted.items():
        archive = tarball(root, key, entry['task'], offline)
        if None in files:
            if not complete(archive, files.pop(None)):
                raise RefillError(f'{archive} differs from the cached copy in the released machine file')
            result[(key, None)] = archive
        result.update({(key, name): path for name, path in package_files(archive, files).items()})
    return result


def pieces(entry, paths):
    """Sorted (offset, length, source file, offset in it) for every range the stripped stream holds as zeros."""
    rows = []
    for member in entry['members']:
        path = paths[(member['source']['package'], member['source'].get('file'))]
        for offset, length, origin in member['ranges']:
            if origin + length > member['bytes']:
                raise ValueError('refill manifest range lies outside ' + member['path'])
            rows.append((offset, length, path, origin))
    return sorted(rows)


class Restored:
    """Read a stripped uncompressed tar stream as the original: listed ranges are filled from local files."""

    def __init__(self, stream, rows, size, sha256, name):
        self.stream = stream
        self.rows = rows
        self.size = size
        self.expected = sha256
        self.name = name
        self.index = 0
        self.position = 0
        self.digest = hashlib.sha256()
        self.handles = {}

    def read(self, size=-1):
        data = self.stream.read(size)
        if not data:
            return data
        data = bytearray(data)
        start, end = self.position, self.position + len(data)
        while self.index < len(self.rows) and self.rows[self.index][0] < end:
            offset, length, path, origin = self.rows[self.index]
            low, high = max(start, offset), min(end, offset + length)
            if low < high:
                if data.count(0, low - start, high - start) != high - low:
                    raise RefillError(f'{self.name} differs from its refill manifest; delete it and run again')
                data[low - start:high - start] = self.source(path, origin + low - offset, high - low)
            if offset + length > end:
                break
            self.index += 1
        self.position = end
        self.digest.update(data)
        return bytes(data)

    def source(self, path, offset, length):
        if path not in self.handles:
            self.handles[path] = path.open('rb')
        handle = self.handles[path]
        handle.seek(offset)
        return handle.read(length)

    def finish(self):
        """Read to the end and accept the stream only if it is the released original."""
        while self.read(8 << 20):
            pass
        for handle in self.handles.values():
            handle.close()
        if self.position != self.size or self.digest.hexdigest() != self.expected:
            raise RefillError(f'restoring {self.name} did not give the released bytes; delete the npm folder in the '
                              'data root and run again')


class ArchiveRestore:
    """Restores one listed archive while Assets.unpack extracts it."""

    def __init__(self, root, entry, offline):
        self.entry = entry
        self.rows = pieces(entry, sources(root, entry, offline))
        self.stream = None

    def wrap(self, stream):
        entry = self.entry
        self.stream = Restored(stream, self.rows, entry['tar_bytes'], entry['tar_sha256'], entry['path'])
        return self.stream

    def finish(self):
        self.stream.finish()


def restore_archive(assets, record):
    entry = archive_entry(record)
    return entry and ArchiveRestore(assets.root, entry, assets.offline)


def restore_layer(assets, entry, stripped):
    """Write the original uncompressed layer of a stripped layer blob; its sha256 is the layer's diff_id."""
    target = Path(assets.root) / 'image_blobs' / entry['diff_id'].removeprefix('sha256:')
    if target.exists() and file_sha256(target) == entry['diff_id'].removeprefix('sha256:'):
        return target
    rows = pieces(entry, sources(assets.root, entry, assets.offline))
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.partial')
    try:
        with Path(stripped).open('rb') as raw, gzip.GzipFile(fileobj=raw) as stream, partial.open('wb') as output:
            restored = Restored(stream, rows, entry['tar_bytes'], entry['diff_id'].removeprefix('sha256:'),
                                'image layer ' + entry['digest'])
            for block in iter(lambda: restored.read(8 << 20), b''):
                output.write(block)
            restored.finish()
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)
    return target


def restore_layers(assets, files):
    """Replace stripped layer blobs by their restored layers; returns the files and the sha256 each must have."""
    files, expected = dict(files), {}
    for digest, path in files.items():
        entry = layer_entry(digest)
        if entry:
            files[digest] = restore_layer(assets, entry, path)
            expected[digest] = entry['diff_id']
    return files, expected


def main():
    parser = argparse.ArgumentParser(description='Download and check the pinned npm tarballs listed in env/refill.json.')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--offline', action='store_true', help='only check tarballs that are already in DATA_ROOT/npm')
    args = parser.parse_args()
    root = Path(args.data_root).resolve()
    tasks = sorted({entry['task'] for entry in manifest()['archives'] + manifest()['layers']})
    paths = {key: str(tarball(root, key, ', '.join(tasks), args.offline)) for key in manifest()['packages']}
    print(json.dumps(paths))


if __name__ == '__main__':
    cli(main)
