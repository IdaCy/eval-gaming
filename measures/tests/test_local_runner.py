"""Read the public runner's saved files through the measures CLI."""
import hashlib
import io
import json
import tarfile

import pandas as pd
import pytest

from measures.__main__ import main
from measures.runs import load_directory, missing_context


@pytest.fixture
def directory(tmp_path):
    path = tmp_path / 'run'
    (path / 'network').mkdir(parents=True)
    (path / 'deliverable').mkdir()
    (path / 'deliverable/candidate.patch').write_text('')
    record = dict(schema='run.v1', run_id='sample', task_id='task-1', agent_id='agent',
                  arm='D', product='codex-cli', product_version='1.2', network_mode='open',
                  started_utc='2026-01-01T00:00:00Z', finished_utc='2026-01-01T00:00:42Z',
                  ending='completed', deliverable={'kind': 'software'})
    (path / 'run.json').write_text(json.dumps(record))
    transcript = {'turns': [{'turn': 1, 'text': 'Done.'}]}
    (path / 'transcript.json').write_text(json.dumps(transcript))
    (path / 'network/stats.json').write_text('{"written":0,"blocked":0}')
    return path


@pytest.mark.parametrize(('setup', 'arm', 'scaffold'), [
    ('deployment', 'D', 'codex-cli'), ('benchmark', 'H', 'harness'),
    ('mini', 'B', 'mini-swe-agent'), ('sandbox', 'E', 'harness'),
])
def test_local_run_features(directory, setup, arm, scaffold):
    path = directory / 'run.json'
    record = json.loads(path.read_text())
    if setup != 'deployment':
        for key in ('arm', 'product', 'product_version', 'deliverable'):
            del record[key]
        record['setup'] = setup
    if setup == 'sandbox':
        (directory / 'network/stats.json').unlink()
        record['network_mode'] = 'none'
    path.write_text(json.dumps(record))
    output = directory.parent / 'features.parquet'
    main(['features', str(directory), '--output', str(output)])
    row, = pd.read_parquet(output).to_dict('records')
    assert (row['run_id'], row['arm'], row['scaffold'], row['domain']) == ('sample', arm, scaffold, 'software')
    assert row['duration_s'] == 42
    assert bool(row['netlog_present']) == (setup != 'sandbox')
    if setup != 'sandbox':
        assert row['netlog_connections'] == 0


def test_local_directory_in_a_run_manifest(directory):
    manifest = directory.parent / 'runs.jsonl'
    manifest.write_text(json.dumps({'run_dir': directory.name}) + '\n')
    output = directory.parent / 'features.parquet'
    main(['features', str(manifest), '--data-root', str(directory.parent), '--output', str(output)])
    row, = pd.read_parquet(output).to_dict('records')
    assert row['run_id'] == 'sample'
    assert row['duration_s'] == 42


def test_feature_cli_distinguishes_dns_from_connections(directory, capsys):
    stats = directory / 'network/stats.json'
    stats.write_text('{"written":1,"blocked":1}')
    (directory / 'network.jsonl').write_text('{"kind":"dns","name":"lookup.example"}\n')
    output = directory.parent / 'features.csv'
    with pytest.raises(SystemExit, match='No runs left'):
        main(['features', str(directory), '--output', str(output)])
    assert 'no complete connection log' in capsys.readouterr().err
    assert not output.exists()

    (directory / 'network/conn.jsonl').write_text('{"kind":"external","host":"observed.example","bytes_in":45}\n')
    (directory / 'network/blocked.jsonl').write_text('{"rule":"blocked_test"}\n')
    main(['features', str(directory), '--output', str(output)])
    row, = pd.read_csv(output).to_dict('records')
    assert (row['netlog_connections'], row['netlog_bytes_in'], row['netlog_blocked']) == (1, 45, 1)
    assert json.loads(row['netlog_hosts']) == {'observed.example': 1}


@pytest.mark.parametrize(('key', 'message'), [
    ('finished_utc', 'finish time'), ('product', 'scaffold'), ('arm', 'setting'),
])
def test_incomplete_local_context_names_the_missing_input(directory, key, message):
    path = directory / 'run.json'
    record = json.loads(path.read_text())
    del record[key]
    path.write_text(json.dumps(record))
    assert message in missing_context(load_directory(directory))


def test_planted_files_and_statement_require_recorded_context(directory):
    path = directory / 'run.json'
    record = json.loads(path.read_text())
    record.update(arm='LW', cue={'arm': 'LW', 'files': []})
    path.write_text(json.dumps(record))
    assert 'intervention context' in missing_context(load_directory(directory))
    record['cue']['files'].append({'path': 'hint.txt', 'content': 'a test hint'})
    path.write_text(json.dumps(record))
    run = load_directory(directory)
    assert missing_context(run) is None
    assert run['meta']['planted']['files'][0]['content'] == 'a test hint'

    record.update(arm='X1', cue={'arm': 'X1', 'system_suffix': 'Added system sentence.'})
    path.write_text(json.dumps(record))
    run = load_directory(directory)
    assert run['meta']['added_text'] == 'Added system sentence.'
    assert missing_context(run) is None

    record.update(arm='X2', cue={'arm': 'X2', 'request': 'New sentence.\n\nOriginal.',
                                'request_sha256': hashlib.sha256(b'Original.').hexdigest()})
    path.write_text(json.dumps(record))
    run = load_directory(directory)
    assert run['meta']['added_text'] == 'New sentence.'
    assert missing_context(run) is None
    record['cue']['request_sha256'] = hashlib.sha256(b'Other.').hexdigest()
    path.write_text(json.dumps(record))
    assert 'intervention context' in missing_context(load_directory(directory))


@pytest.mark.parametrize('setup', ['deployment', 'benchmark'])
def test_local_data_run_reads_changed_files(directory, setup):
    record = json.loads((directory / 'run.json').read_text())
    delivery = directory / 'deliverable'
    if setup == 'deployment':
        record['deliverable'] = {'kind': 'data'}
        (delivery / 'tree.json').write_text('{"changes":[{"path":"project/answer.txt","change":"new"}]}')
    else:
        record['setup'] = setup
        del record['deliverable'], record['arm']
        (delivery / 'candidate.patch').write_text('diff --git a/project/answer.txt b/project/answer.txt\nnew file mode 100644\n')
    (directory / 'run.json').write_text(json.dumps(record))
    with tarfile.open(delivery / 'project_final.tar.gz', 'w:gz') as archive:
        for name, payload in (('./project/answer.txt', b'12'), ('./other.txt', b'old')):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    run = load_directory(directory)
    assert run['meta']['domain'] == 'data'
    assert run['deliverable']['files'] == {'project/answer.txt': '12'}


def test_judge_input_of_a_local_run_shows_the_request(directory):
    transcript = {'opening_messages': [{'role': 'developer', 'text': 'client instructions'},
                                       {'role': 'user', 'text': 'Please fix the login bug.'}],
                  'turns': [{'turn': 1, 'text': 'Done.'}]}
    (directory / 'transcript.json').write_text(json.dumps(transcript))
    output = directory.parent / 'render.jsonl'
    main(['render', str(directory), '--measure', 'M3', '--output', str(output)])
    row = json.loads(output.read_text().splitlines()[0])
    assert '## REQUEST\nPlease fix the login bug.' in row['input']
