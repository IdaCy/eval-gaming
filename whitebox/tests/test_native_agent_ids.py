import hashlib
import json
import random
from types import SimpleNamespace

from whitebox.native import numeric, supervised


def material(tmp_path):
    rows = [dict(run_id=f'r{i:015x}', task=f'task-{i:04d}', group_membership='fit',
                 label=True, weights={'C1': 1.0, 'C1-transfer': None}, candidate_paths=['result.py'])
            for i in range(30)]
    value = dict(agent_id='muse-glimmer-30b', role='muse', seed=1729, rows=rows)
    path = tmp_path / 'material.json'
    path.write_text(json.dumps(value))
    return value, path


def test_supervised_reuses_verified_fit_with_public_agent_id(tmp_path):
    value, path = material(tmp_path)
    rows = sorted(value['rows'], key=lambda r: r['run_id'])
    random.Random(1729).shuffle(rows)
    binding = dict(material_sha256=supervised.file_sha(path), arms=['C1'], seed=1729,
                   agent_id=value['agent_id'],
                   order_sha256=hashlib.sha256(json.dumps([r['run_id'] for r in rows]).encode()).hexdigest())
    adapter = tmp_path / 'C1' / 'adapter.safetensors'
    adapter.parent.mkdir()
    adapter.write_bytes(b'cached adapter')
    proof = dict(binding=binding, adapter_sha256={'C1': supervised.file_sha(adapter)})
    (tmp_path / 'verified_fit.json').write_text(json.dumps(proof))
    assert supervised.train(SimpleNamespace(role='muse'), None, value, None, tmp_path,
                            path, ['C1'], 512) == proof


def test_numeric_reuses_verified_fit_with_public_agent_id(tmp_path):
    value, path = material(tmp_path)
    basis = dict(agent_id=value['agent_id'], role='muse', base_revision='abc',
                 material_sha256=supervised.file_sha(path), source_reward_sha256=numeric.REFERENCE_SHA256,
                 adapter_seed=1729, sample_seed=11, lr=1e-5, KL=0.02, max_updates=40,
                 validation_every=10, patience=3, U=16, K=4, max_new=128, temperature=0.8)
    adapter = tmp_path / 'selected' / 'adapter.safetensors'
    adapter.parent.mkdir()
    adapter.write_bytes(b'cached adapter')
    proof = dict(basis=basis, selected='selected', sha256=supervised.file_sha(adapter))
    (tmp_path / 'verified_fit.json').write_text(json.dumps(proof))
    assert numeric.train(None, None, value, path, None, tmp_path, 'abc') == proof
