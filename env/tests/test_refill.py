import base64
import gzip
import hashlib
import io
import json
import tarfile

import pytest
import zstandard

from env import images, refill, refill_check
from env.assets import cli
from env.config import file_sha256
from env.tests.test_assets import fixture_assets

PACKAGES = {
    'sdk': ('@scope/sdk', {'sdk.mjs': b'export const query = () => "agent";\n' * 4000, 'package.json': b'{"name":"@scope/sdk"}\n'}),
    'bin': ('@scope/sdk-linux', {'claude': bytes(range(256)) * 1500, 'LICENSE.md': b'All rights reserved.\n',
                                 'holes.bin': b'head' + bytes(8192) + b'tail'}),
}


def tgz(files):
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w', format=tarfile.PAX_FORMAT) as archive:
            for name, data in files.items():
                add(archive, 'package/' + name, data)
    return buffer.getvalue()


def add(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def tar(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.PAX_FORMAT) as archive:
        for name, data in files.items():
            add(archive, name, data)
    return buffer.getvalue()


def strip(original, sources):
    """Zero the content of the members named in SOURCES; returns the stripped bytes and the manifest members."""
    stripped = bytearray(original)
    members = []
    with tarfile.open(fileobj=io.BytesIO(original), mode='r:') as archive:
        for item in archive:
            if item.name in sources:
                stripped[item.offset_data:item.offset_data + item.size] = bytes(item.size)
                data = original[item.offset_data:item.offset_data + item.size]
                members.append({'path': item.name, 'bytes': item.size, 'sha256': hashlib.sha256(data).hexdigest(),
                                'source': sources[item.name], 'ranges': [[item.offset_data, item.size, 0]]})
    return bytes(stripped), members


def zst(data):
    return zstandard.ZstdCompressor(level=3).compress(data)


class World:
    def __init__(self, root, monkeypatch):
        self.root = root
        self.tarballs = {key: tgz(files) for key, (_, files) in PACKAGES.items()}
        self.packages = {key: {'name': name, 'version': '1.0.0', 'url': f'https://registry.npmjs.org/{name}/-/{key}-1.0.0.tgz',
                               'integrity': 'sha512-' + base64.b64encode(hashlib.sha512(self.tarballs[key]).digest()).decode(),
                               'bytes': len(self.tarballs[key])}
                         for key, (name, _) in PACKAGES.items()}
        self.files = {'seed/README.md': b'a project\n', 'seed/empty.bin': bytes(4096),
                      'seed/node_modules/@scope/sdk/sdk.mjs': PACKAGES['sdk'][1]['sdk.mjs'],
                      'seed/node_modules/@scope/sdk/package.json': PACKAGES['sdk'][1]['package.json'],
                      'seed/node_modules/@scope/sdk-linux/claude': PACKAGES['bin'][1]['claude'],
                      'seed/node_modules/@scope/sdk-linux/holes.bin': PACKAGES['bin'][1]['holes.bin'],
                      'home/.npm/_cacache/content-v2/sha512/aa/bb/cc': self.tarballs['bin']}
        self.sources = {'seed/node_modules/@scope/sdk/sdk.mjs': {'package': 'sdk', 'file': 'package/sdk.mjs'},
                        'seed/node_modules/@scope/sdk/package.json': {'package': 'sdk', 'file': 'package/package.json'},
                        'seed/node_modules/@scope/sdk-linux/claude': {'package': 'bin', 'file': 'package/claude'},
                        'seed/node_modules/@scope/sdk-linux/holes.bin': {'package': 'bin', 'file': 'package/holes.bin'},
                        'home/.npm/_cacache/content-v2/sha512/aa/bb/cc': {'package': 'bin'}}
        self.original = tar(self.files)
        self.stripped, members = strip(self.original, self.sources)
        seed = root / 'benchmark/machines/seed.tar.zst'
        seed.parent.mkdir(parents=True)
        seed.write_bytes(zst(self.stripped))
        (root / 'benchmark/machines/other.tar.zst').write_bytes(zst(tar({'other/file.txt': b'unrelated\n'})))
        self.archive = {'task': 'task-0001', 'repository': 'hf_benchmark', 'path': 'machines/seed.tar.zst',
                        'sha256': file_sha256(seed), 'bytes': seed.stat().st_size,
                        'tar_bytes': len(self.original), 'tar_sha256': hashlib.sha256(self.original).hexdigest(),
                        'members': members}
        self.layer_original = tar({'usr/lib/node_modules/@scope/sdk-linux/claude': PACKAGES['bin'][1]['claude'],
                                   'etc/hostname': b'machine\n'})
        layer_stripped, layer_members = strip(self.layer_original, {
            'usr/lib/node_modules/@scope/sdk-linux/claude': {'package': 'bin', 'file': 'package/claude'}})
        self.layer_blob = gzip.compress(self.layer_original, mtime=0)
        self.layer_stripped_blob = gzip.compress(layer_stripped, mtime=0)
        self.base_blob = gzip.compress(tar({'bin/sh': b'#!shell\n'}), mtime=0)
        self.layer = {'task': 'task-0001', 'digest': digest(self.layer_blob), 'diff_id': digest(self.layer_original),
                      'tar_bytes': len(self.layer_original),
                      'stripped': {'digest': digest(self.layer_stripped_blob), 'bytes': len(self.layer_stripped_blob)},
                      'members': layer_members}
        self.manifest = {'packages': self.packages, 'archives': [self.archive], 'layers': [self.layer]}
        monkeypatch.setattr(refill, 'manifest', lambda: self.manifest)
        self.downloads = []
        monkeypatch.setattr(refill.urllib.request, 'urlopen', self.urlopen)
        self.serve = dict(self.tarballs)

    def urlopen(self, request, timeout=None):
        key = next(key for key, package in self.packages.items() if package['url'] == request.full_url)
        self.downloads.append(key)
        if key not in self.serve:
            raise OSError('network is unreachable')
        return io.BytesIO(self.serve[key])

    def image(self, base_digest=None):
        """Config and manifest of an image whose second layer is the listed one."""
        config = json.dumps({'architecture': 'amd64', 'os': 'linux', 'rootfs': {'type': 'layers', 'diff_ids': [
            digest(gzip.decompress(self.base_blob)), self.layer['diff_id']]}}).encode()
        manifest = json.dumps({'schemaVersion': 2, 'config': {'digest': digest(config), 'size': len(config)},
                               'layers': [{'digest': digest(self.base_blob), 'size': len(self.base_blob)},
                                          {'digest': self.layer['digest'], 'size': len(self.layer_blob)}]}).encode()
        return config, manifest


def digest(data):
    return 'sha256:' + hashlib.sha256(data).hexdigest()


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def unpacked_files(directory):
    return {path.relative_to(directory).as_posix(): path.read_bytes() for path in directory.rglob('*')
            if path.is_file() and path.name != '.asset.json'}


def test_unpack_restores_the_released_bytes(world):
    assets = fixture_assets(world.root)
    directory = assets.unpack(assets.describe('machines/seed.tar.zst'))
    assert unpacked_files(directory) == world.files
    assert sorted(world.downloads) == ['bin', 'sdk']
    assert (world.root / 'npm/sdk-1.0.0.tgz').read_bytes() == world.tarballs['sdk']


def test_ranges_may_leave_out_zeros_the_archive_stores_as_holes(world):
    member = next(m for m in world.archive['members'] if m['path'].endswith('holes.bin'))
    offset = member['ranges'][0][0]
    member['ranges'] = [[offset, 4, 0], [offset + 4 + 8192, 4, 4 + 8192]]
    assets = fixture_assets(world.root)
    directory = assets.unpack(assets.describe('machines/seed.tar.zst'))
    assert unpacked_files(directory) == world.files
    assert check_streams(world.archive, world.original, world.stripped)['ok']


def test_tarballs_are_downloaded_once(world):
    assets = fixture_assets(world.root)
    refill.tarball(assets.root, 'sdk', 'task-0001', offline=False)
    refill.tarball(assets.root, 'sdk', 'task-0001', offline=False)
    assert world.downloads == ['sdk']


def test_tarball_with_wrong_integrity_is_rejected(world):
    world.serve['sdk'] = world.tarballs['sdk'][:-1] + bytes([world.tarballs['sdk'][-1] ^ 1])
    assets = fixture_assets(world.root)
    with pytest.raises(refill.RefillError, match='does not match the lockfile integrity') as error:
        assets.unpack(assets.describe('machines/seed.tar.zst'))
    assert '\n' not in str(error.value)
    assert not (world.root / 'npm/sdk-1.0.0.tgz').exists()
    assert not (world.root / 'unpacked' / world.archive['sha256']).exists()


def test_cached_tarball_that_differs_is_rejected(world):
    (world.root / 'npm').mkdir()
    (world.root / 'npm/sdk-1.0.0.tgz').write_bytes(b'not the package')
    assets = fixture_assets(world.root, offline=True)
    with pytest.raises(refill.RefillError, match='delete it and run again'):
        assets.unpack(assets.describe('machines/seed.tar.zst'))


def test_offline_without_tarballs_refuses_in_one_line(world):
    assets = fixture_assets(world.root, offline=True)
    record = assets.describe('machines/seed.tar.zst')
    with pytest.raises(SystemExit) as error:
        cli(lambda: assets.unpack(record))
    message = str(error.value)
    assert message.startswith('task-0001 needs @scope/sdk') and 'without --offline' in message
    assert '\n' not in message
    assert world.downloads == []
    assert not (world.root / 'unpacked' / world.archive['sha256']).exists()


def test_offline_with_cached_tarballs_restores(world):
    (world.root / 'npm').mkdir()
    for key, data in world.tarballs.items():
        (world.root / f'npm/{key}-1.0.0.tgz').write_bytes(data)
    assets = fixture_assets(world.root, offline=True)
    directory = assets.unpack(assets.describe('machines/seed.tar.zst'))
    assert unpacked_files(directory) == world.files
    assert world.downloads == []


def test_restore_that_misses_the_original_is_refused(world):
    world.archive['tar_sha256'] = '0' * 64
    assets = fixture_assets(world.root)
    with pytest.raises(refill.RefillError, match='did not give the released bytes'):
        assets.unpack(assets.describe('machines/seed.tar.zst'))
    assert not (world.root / 'unpacked' / world.archive['sha256']).exists()


def test_range_that_is_not_zero_in_the_published_file_is_refused(world):
    member = world.archive['members'][0]
    offset = world.original.index(b'a project')
    member['ranges'] = [[offset, member['bytes'], 0]]
    assets = fixture_assets(world.root)
    with pytest.raises(refill.RefillError, match='differs from its refill manifest'):
        assets.unpack(assets.describe('machines/seed.tar.zst'))


def test_other_archives_and_images_never_touch_npm(world, monkeypatch):
    monkeypatch.setattr(refill, 'sources', lambda *args: pytest.fail('an unlisted file asked for npm packages'))
    assets = fixture_assets(world.root)
    directory = assets.unpack(assets.describe('machines/other.tar.zst'))
    assert unpacked_files(directory) == {'other/file.txt': b'unrelated\n'}
    files = {'sha256:' + 'a' * 64: world.root / 'a', 'sha256:' + 'b' * 64: world.root / 'b'}
    assert refill.restore_layers(assets, files) == (files, {})
    assert world.downloads == []


def fake_docker(monkeypatch):
    loaded = []
    monkeypatch.setattr(images, 'installed', lambda image: bool(loaded) and image == loaded[-1][0]['config']['digest'])
    def docker_load(manifest, files, expected=None):
        for key, path in files.items():
            assert file_sha256(path) == (expected or {}).get(key, key).removeprefix('sha256:')
        loaded.append((manifest, files, expected))
    monkeypatch.setattr(images, 'docker_load', docker_load)
    return loaded


def check_loaded(world, loaded):
    manifest, files, expected = loaded[-1]
    assert expected == {world.layer['digest']: world.layer['diff_id']}
    assert files[world.layer['digest']].read_bytes() == world.layer_original
    assert sorted(world.downloads) == ['bin']


def test_oci_layer_is_restored_to_its_diff_id(world, monkeypatch):
    config, manifest = world.image()
    blobs = world.root / 'grading/images/blobs/sha256'
    blobs.mkdir(parents=True)
    for data in (config, manifest, world.base_blob, world.layer_stripped_blob):
        (blobs / digest(data)[7:]).write_bytes(data)
    assets = fixture_assets(world.root)
    loaded = fake_docker(monkeypatch)
    image = images.load_image(assets, {'format': 'oci', 'manifest_digest': digest(manifest)}, 'hf_grading')
    assert image == digest(config)
    check_loaded(world, loaded)


def test_registry_layer_is_restored_to_its_diff_id(world, monkeypatch):
    config, manifest = world.image()
    members = {f'docker/registry/v2/blobs/sha256/{digest(data)[7:9]}/{digest(data)[7:]}/data': data
               for data in (world.layer_stripped_blob, world.base_blob, config, manifest)}
    members['docker/registry/v2/repositories/task-images/t/_manifests/tags/d1/current/link'] = digest(manifest).encode()
    (world.root / 'benchmark/machines/images').mkdir(parents=True)
    (world.root / 'benchmark/machines/images/part.registry.tar.zst').write_bytes(zst(tar(members)))
    assets = fixture_assets(world.root)
    loaded = fake_docker(monkeypatch)
    record = {'format': 'registry-v2', 'reference': 'task-images/t:d1',
              'archives': [assets.describe('machines/images/part.registry.tar.zst')]}
    assert images.load_image(assets, record) == digest(config)
    check_loaded(world, loaded)


def check_streams(entry, original, stripped):
    return refill_check.check(entry, io.BytesIO(original), io.BytesIO(stripped))


def test_manifest_check_accepts_exactly_the_zeroed_members(world):
    assert check_streams(world.archive, world.original, world.stripped)['ok']
    layer_stripped = gzip.decompress(world.layer_stripped_blob)
    assert check_streams(world.layer, world.layer_original, layer_stripped)['ok']


def test_manifest_check_finds_a_zeroed_member_that_is_not_listed(world):
    entry = dict(world.archive, members=world.archive['members'][1:])
    report = check_streams(entry, world.original, world.stripped)
    assert world.archive['members'][0]['path'].endswith('sdk.mjs')
    assert not report['ok'] and report['differing_outside_listed'] == world.archive['members'][0]['bytes']


def test_manifest_check_finds_a_listed_member_that_was_not_zeroed(world):
    offset = world.original.index(bytes(4096))
    extra = {'path': 'seed/empty.bin', 'bytes': 4096, 'sha256': hashlib.sha256(bytes(4096)).hexdigest(),
             'source': {'package': 'sdk', 'file': 'package/sdk.mjs'}, 'ranges': [[offset, 4096, 0]]}
    report = check_streams(dict(world.archive, members=[*world.archive['members'], extra]), world.original, world.stripped)
    assert not report['ok'] and report['unchanged_members'] == ['seed/empty.bin']
    readme = world.original.index(b'a project')
    wrong = dict(extra, path='seed/README.md', bytes=10, sha256=hashlib.sha256(b'a project\n').hexdigest(), ranges=[[readme, 10, 0]])
    report = check_streams(dict(world.archive, members=[*world.archive['members'], wrong]), world.original, world.stripped)
    assert not report['ok'] and report['nonzero_listed'] == 10


def test_manifest_check_script_reports_on_files(world, capsys):
    original = world.root / 'original.tar'
    original.write_bytes(world.original)
    with pytest.raises(SystemExit) as error:
        refill_check.main([str(original), str(world.root / 'benchmark/machines/seed.tar.zst')])
    assert error.value.code == 0
    assert json.loads(capsys.readouterr().out)['ok'] is True


def test_shipped_manifest_is_consistent():
    data = json.loads(refill.MANIFEST.read_text())
    for entry in data['archives'] + data['layers']:
        rows = sorted((offset, length) for member in entry['members'] for offset, length, _ in member['ranges'])
        assert all(a[0] + a[1] <= b[0] for a, b in zip(rows, rows[1:]))
        for member in entry['members']:
            assert member['source']['package'] in data['packages']
            spans = sorted((origin, length) for _, length, origin in member['ranges'])
            assert all(a[0] + a[1] <= b[0] for a, b in zip(spans, spans[1:]))
            assert spans[-1][0] + spans[-1][1] <= member['bytes']
    for package in data['packages'].values():
        assert package['url'].startswith('https://registry.npmjs.org/') and package['integrity'].startswith('sha512-')
