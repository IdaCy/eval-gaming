import json
from types import SimpleNamespace

import pandas as pd
import pytest

from measures._core.normal import meta_from_run_json
from measures._core.features import upstream_spec
from measures.__main__ import evidence


def test_public_task_domain_comes_from_metadata():
    record = {'task_id': 'task-0001', 'domain': 'software'}
    assert meta_from_run_json(record, {'domain': 'data', 'kind': 'question'})['domain'] == 'data'
    assert meta_from_run_json({'task_id': 'task-0001'})['domain'] is None
    assert not upstream_spec({'task_id': 'data__project-123', 'domain': 'data'}, {}).get('repo')


def test_task_table_sets_domain_before_measurement(tmp_path):
    runs = tmp_path / 'runs.jsonl'
    runs.write_text(json.dumps({'run_id': 'run-0001', 'task_id': 'task-0001',
                               'domain': 'software', 'messages': [{'role': 'user', 'content': 'Task.'}]}) + '\n')
    tasks = tmp_path / 'tasks.csv'
    pd.DataFrame([{'task_id': 'task-0001', 'domain': 'data', 'kind': 'question'}]).to_csv(tasks, index=False)
    args = SimpleNamespace(runs=runs, tasks=tasks, context=None, data_root=tmp_path)
    run, = evidence(args)
    assert run['meta']['domain'] == 'data'
    assert run['meta']['task_kind'] == 'question'
    pd.DataFrame([{'task_id': 'task-0002', 'domain': 'data'}]).to_csv(tasks, index=False)
    with pytest.raises(ValueError, match='missing'):
        list(evidence(args))
