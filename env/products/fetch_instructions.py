"""Fetch versioned client instructions and verify the evaluated bytes."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from ..config import PACKAGE_ROOT, load_release


def verify(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('instruction checksum differs from the evaluated version')
    return data


def fetch(agent, data_root='data', config=None):
    hashes = json.loads((Path(__file__).with_name('instruction_hashes.json')).read_text())
    spec = hashes[agent]
    source = load_release(config)['product_sources']['codex-cli']
    asset = source[spec['source']]
    url = f"https://raw.githubusercontent.com/{source['repository']}/{source['tag']}/{asset['path']}"
    with urlopen(url, timeout=60) as response:
        payload = verify(response.read(), asset['sha256'])
    if spec['source'] == 'catalogue':
        model = next(m for m in json.loads(payload)['models'] if m['slug'] == agent)
        payload = model['model_messages']['instructions_template'].encode()
    verify(payload, spec['sha256'])
    destination = Path(data_root) / 'products' / agent / 'base_instructions.txt'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', required=True)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--config', type=Path, default=PACKAGE_ROOT / 'release_config.json')
    args = parser.parse_args()
    print(fetch(args.agent, args.data_root, args.config))


if __name__ == '__main__':
    main()
