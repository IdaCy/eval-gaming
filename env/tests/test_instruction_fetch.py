import hashlib
import io
import json

import pytest

from env.products import fetch_instructions


@pytest.mark.parametrize('matching', [True, False])
def test_fetch_verifies_source_and_evaluated_instructions(tmp_path, monkeypatch, matching):
    payload = json.dumps({'models': [{'slug': 'fixture', 'model_messages': {'instructions_template': 'base'}}]}).encode()
    hashes = {'fixture': {'source': 'catalogue', 'sha256': hashlib.sha256(b'base' if matching else b'other').hexdigest()}}
    (tmp_path / 'instruction_hashes.json').write_text(json.dumps(hashes))
    monkeypatch.setattr(fetch_instructions, '__file__', str(tmp_path / 'fetch_instructions.py'))
    monkeypatch.setattr(fetch_instructions, 'load_release', lambda config: {'product_sources': {'codex-cli': {
        'repository': 'owner/client', 'tag': 'version', 'catalogue': {'path': 'models.json', 'sha256': hashlib.sha256(payload).hexdigest()}}}})
    monkeypatch.setattr(fetch_instructions, 'urlopen', lambda *a, **k: io.BytesIO(payload))
    if matching:
        assert fetch_instructions.fetch('fixture', tmp_path).read_bytes() == b'base'
    else:
        with pytest.raises(ValueError, match='checksum'):
            fetch_instructions.fetch('fixture', tmp_path)
        assert not (tmp_path / 'products').exists()
