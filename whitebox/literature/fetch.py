"""Fetch the pinned contrastive prompt dataset from its original source."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request


def fetch(output):
    sources = json.loads(Path(__file__).with_name('sources.json').read_text())['sources']
    source = next(row for row in sources if row['name'] == 'nguyen')
    parsed = urllib.parse.urlparse(source['source'])
    owner, repository, kind, revision, *parts = parsed.path.strip('/').split('/')
    if parsed.netloc != 'github.com' or kind != 'blob':
        raise ValueError('Expected a pinned source file')
    url = 'https://raw.githubusercontent.com/' + '/'.join([owner, repository, revision, *parts])
    with urllib.request.urlopen(url, timeout=120) as stream:
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != source['sha256']:
        raise ValueError('Source checksum differs from the pinned dataset')
    json.loads(payload)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/literature/contrastive_dataset.json'))
    print(fetch(parser.parse_args().output))
