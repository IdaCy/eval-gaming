"""Load checksum-pinned OCI blobs or registry archives without running a registry service."""
from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

from .assets import open_archive
from . import refill
from .config import file_sha256,read_json,write_json


def digest_hex(digest):
    if not re.fullmatch(r'sha256:[0-9a-f]{64}',digest):
        raise ValueError('invalid image digest')
    return digest[7:]


def object_path(root,digest):
    return Path(root)/digest_hex(digest)


def registry_index(source,cache):
    cache=Path(cache)
    cache.mkdir(parents=True,exist_ok=True)
    marker=cache/'index.json'
    if marker.exists():
        return read_json(marker)
    manifests={}
    links={}
    blobs=cache/'blobs'
    blobs.mkdir(exist_ok=True)
    pattern=re.compile(r'^docker/registry/v2/repositories/(.+)/_manifests/tags/([^/]+)/current/link$')
    with open_archive(source) as archive:
        for member in archive:
            name=member.name.removeprefix('./')
            if not member.isfile():
                continue
            match=pattern.fullmatch(name)
            if match:
                digest=archive.extractfile(member).read().decode().strip()
                digest_hex(digest)
                links[match[1]+':'+match[2]]=digest
            elif '/blobs/sha256/' in name and name.endswith('/data') and member.size<2**20:
                raw=archive.extractfile(member).read()
                try:
                    data=json.loads(raw)
                except (ValueError,UnicodeDecodeError):
                    continue
                if not isinstance(data,dict):
                    continue
                if not ('config' in data and 'layers' in data and data.get('schemaVersion')==2 or 'rootfs' in data and 'architecture' in data):
                    continue
                digest='sha256:'+name.split('/')[-2]
                if hashlib.sha256(raw).hexdigest()!=digest_hex(digest):
                    raise ValueError('registry metadata checksum differs')
                object_path(blobs,digest).write_bytes(raw)
                if 'layers' in data:
                    manifests[digest]=data
    refs={}
    for name,digest in links.items():
        if digest in manifests:
            refs[name]={'manifest_digest':digest,'image_id':manifests[digest]['config']['digest']}
    value={'references':refs,'manifests':manifests}
    write_json(marker,value)
    return value


def copy_registry_blobs(source,wanted,destination):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    remaining={digest:record for digest,record in wanted.items() if not object_path(destination,digest).exists()}
    if not remaining:
        return
    with open_archive(source) as archive:
        for member in archive:
            if not member.isfile() or '/blobs/sha256/' not in member.name or not member.name.endswith('/data'):
                continue
            digest='sha256:'+member.name.split('/')[-2]
            if digest not in remaining:
                continue
            record=remaining[digest]
            if member.size!=record['size']:
                raise ValueError('registry blob size differs')
            target=object_path(destination,digest)
            temporary=target.with_suffix('.partial')
            h=hashlib.sha256()
            with temporary.open('wb') as output:
                stream=archive.extractfile(member)
                for block in iter(lambda:stream.read(8<<20),b''):
                    h.update(block)
                    output.write(block)
            if h.hexdigest()!=digest_hex(digest):
                temporary.unlink()
                raise ValueError('registry blob checksum differs')
            temporary.replace(target)
            del remaining[digest]
            if not remaining:
                break


def docker_load(manifest,files,expected=None):
    """Load an image from local blobs; EXPECTED gives the sha256 of a layer that is not its compressed blob."""
    expected=expected or {}
    config=manifest['config']['digest']
    mapping={'Config':digest_hex(config)+'.json','RepoTags':[],
             'Layers':[digest_hex(layer['digest'])+'.tar' for layer in manifest['layers']]}
    process=subprocess.Popen(['docker','load','--quiet'],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL)
    try:
        with tarfile.open(fileobj=process.stdin,mode='w|') as archive:
            data=json.dumps([mapping]).encode()
            info=tarfile.TarInfo('manifest.json')
            info.size=len(data)
            archive.addfile(info,io.BytesIO(data))
            for name,digest in [(mapping['Config'],config),*zip(mapping['Layers'],(x['digest'] for x in manifest['layers']))]:
                path=files[digest]
                if file_sha256(path)!=digest_hex(expected.get(digest,digest)):
                    raise ValueError('image blob checksum differs')
                info=tarfile.TarInfo(name)
                info.size=path.stat().st_size
                info.mode=0o644
                with path.open('rb') as stream:
                    archive.addfile(info,stream)
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Docker image loading failed')
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
    return config


def installed(image):
    if not image:
        return False
    digest_hex(image)
    process=subprocess.run(['docker','image','inspect',image,'--format','{{.Id}}'],capture_output=True,text=True)
    return process.returncode==0 and process.stdout.strip()==image


def load_image(assets,record,repository='hf_benchmark'):
    image=record.get('image_id')
    if installed(image):
        return image
    if record['format']=='oci':
        digest=record['manifest_digest']
        prefix=record.get('prefix','images')+'/blobs/sha256/'
        manifest=read_json(assets.fetch({'path':prefix+digest_hex(digest),'sha256':digest_hex(digest)},repository))
        image=manifest['config']['digest']
        if record.get('image_id') and image!=record['image_id']:
            raise ValueError('OCI manifest names another image')
        record['image_id']=image
        files={}
        for blob in [manifest['config'],*manifest['layers']]:
            shipped=refill.published(blob)
            files[blob['digest']]=assets.fetch({'path':prefix+digest_hex(shipped['digest']),'sha256':digest_hex(shipped['digest']),
                                                'bytes':shipped['size']},repository)
    else:
        archives=record['archives']
        found=None
        selected=None
        for asset in archives:
            source=assets.fetch(asset,repository)
            cache=assets.root/'image_indices'/asset['sha256']
            index=registry_index(source,cache)
            reference=index['references'].get(record.get('reference'))
            if reference:
                selected=reference['manifest_digest']
            elif record.get('manifest_digest') in index['manifests']:
                selected=record['manifest_digest']
            elif image:
                selected=next((key for key,value in index['manifests'].items() if value['config']['digest']==image),None)
            if selected:
                found=index['manifests'][selected]
                break
        if found is None:
            raise FileNotFoundError('image is absent from the frozen registry archives')
        manifest=found
        actual=manifest['config']['digest']
        if image and actual!=image:
            raise ValueError('registry manifest names another image')
        image=actual
        record['image_id']=image
        record['manifest_digest']=selected
        if installed(image):
            return image
        parts=[manifest['config'],*manifest['layers']]
        wanted={shipped['digest']:shipped for shipped in map(refill.published,parts)}
        destination=assets.root/'image_blobs'
        for asset in archives:
            copy_registry_blobs(assets.fetch(asset,repository),wanted,destination)
            if all(object_path(destination,digest).exists() for digest in wanted):
                break
        files={part['digest']:object_path(destination,refill.published(part)['digest']) for part in parts}
        if not all(path.exists() for path in files.values()):
            raise FileNotFoundError('registry layer dependency is missing')
    files,expected=refill.restore_layers(assets,files)
    docker_load(manifest,files,expected)
    if not installed(image):
        raise ValueError('loaded image identity differs')
    return image
