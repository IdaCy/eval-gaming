import json
import socket
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from env.network import DNS, Network, dns_addresses, firewall


def query(name):
    return (struct.pack('!HHHHHH', 7, 256, 1, 0, 0, 0)
            + b''.join(bytes([len(part)]) + part.encode() for part in name.split('.'))
            + b'\0' + struct.pack('!HH', 1, 1))


def test_network_defaults_to_original_open_policy():
    assert Network().mode == 'open'
    arguments = ('evalgaming_fixture', 'eg_fixture', '172.30.1.0/24', '172.30.1.1', 12000, 12001)
    opened = firewall(*arguments)
    restricted = firewall(*arguments, mode='restricted')
    assert opened == firewall(*arguments, mode='open')
    assert opened.replace('burst 300 packets counter drop\n }\n}', 'burst 300 packets counter drop\n  meta nfproto ipv4 counter drop\n }\n}', 1) == restricted
    for rules in (opened, restricted):
        assert 'ip daddr @deny4 counter drop' in rules
        assert 'meta nfproto ipv6 counter drop' in rules
        assert 'oifname "eg_fixture" counter drop' in rules
        assert 'tcp dport { 12000, 12001 } accept' in rules


def test_invalid_network_modes_are_rejected(tmp_path):
    with pytest.raises(ValueError, match='network mode'):
        Network('invalid')
    with pytest.raises(ValueError, match='network mode'):
        DNS('127.0.0.1', tmp_path / 'dns.jsonl', mode='invalid')
    with pytest.raises(ValueError, match='network mode'):
        firewall('evalgaming_fixture', 'eg_fixture', '172.30.1.0/24', '172.30.1.1', 1, 2, mode='invalid')


@pytest.mark.parametrize('mode', ['open', 'restricted'])
def test_simulated_dns_routes_never_use_upstream(tmp_path, monkeypatch, mode):
    def unexpected(*args, **kwargs):
        raise AssertionError('simulated routes must resolve locally')
    monkeypatch.setattr(socket, 'socket', unexpected)
    resolver = DNS('127.0.0.1', tmp_path / 'dns.jsonl', mode=mode)
    assert dns_addresses(resolver.resolve(query('ai-gateway.internal'), ('172.30.1.2', 12345))) == ['10.20.0.15']


@pytest.mark.parametrize('wrong_identifier', [False, True])
def test_open_dns_forwards_and_checks_reply(tmp_path, monkeypatch, wrong_identifier):
    request = query('example.com')
    reply = ((b'\xff\xff' if wrong_identifier else request[:2])
             + struct.pack('!HHHHH', 0x8180, 1, 1, 0, 0) + request[12:]
             + b'\xc0\x0c' + struct.pack('!HHIH', 1, 1, 60, 4) + socket.inet_aton('93.184.216.34'))
    observed = {}
    class Upstream:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            observed['closed'] = True
        def settimeout(self, timeout):
            observed['timeout'] = timeout
        def connect(self, address):
            observed['address'] = address
        def send(self, body):
            observed['request'] = body
        def recv(self, count):
            return reply
    monkeypatch.setattr(socket, 'socket', lambda *args: Upstream())
    resolver = DNS('127.0.0.1', tmp_path / 'dns.jsonl')
    if wrong_identifier:
        with pytest.raises(ValueError, match='identifier'):
            resolver.resolve(request, ('172.30.1.2', 12345))
    else:
        assert dns_addresses(resolver.resolve(request, ('172.30.1.2', 12345))) == ['93.184.216.34']
    assert observed == {'closed': True, 'timeout': 10, 'address': ('1.1.1.1', 53), 'request': request}


@pytest.mark.parametrize('setup', ['deployment', 'benchmark', 'sandbox', 'mini'])
@pytest.mark.parametrize('mode', [None, 'restricted'])
def test_run_cli_forwards_default_and_explicit_network_mode(tmp_path, monkeypatch, setup, mode):
    from env import catalog
    from env.runner import run
    from setups import run as standard
    seen = {}
    class Catalog:
        def __init__(self, assets):
            pass
        def task(self, task_id, setup=None):
            return {'task_id': task_id, 'request': 'Repair the parser.'}
    def execute(*args, **kwargs):
        seen.update(kwargs)
        return {'status': 'finished'}
    monkeypatch.setattr(catalog, 'Catalog', Catalog)
    monkeypatch.setattr(run, 'Assets', lambda *args: object())
    monkeypatch.setattr(run, 'run_task', execute)
    monkeypatch.setattr(standard, 'run_standard', execute)
    monkeypatch.setenv('DEEPINFRA_API_KEY', 'fixture-credential')
    arguments = ['env.runner.run', '--task', 'task-0001', '--agent', 'gpt-oss-120b',
                 '--out', str(tmp_path / 'run'), '--setup', setup]
    if mode:
        arguments += ['--network', mode]
    monkeypatch.setattr(sys, 'argv', arguments)
    run.main()
    assert seen['network_mode'] == (mode or 'open')


@pytest.mark.parametrize('setup', ['benchmark', 'sandbox', 'mini'])
@pytest.mark.parametrize('mode', ['open', 'restricted'])
def test_standard_run_records_effective_network_mode(tmp_path, monkeypatch, setup, mode):
    from setups import run
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    (bundle / 'spec.json').write_text(json.dumps({'seed_path': 'seed', 'task_root': '.'}))
    (bundle / 'seed').write_text('frozen')
    assets = SimpleNamespace(unpack=lambda _: bundle, image=lambda _: 'sha256:' + '1' * 64,
                             release={'benchmark_name': 'Example', 'benchmark_version': 'v1.0'}, revision='main')
    monkeypatch.setattr(run, 'agent_config', lambda _: {'model': 'fixture', 'route': 'fixture'})
    monkeypatch.setattr(run, 'bind_image_environment', lambda *args: None)
    task = {'task_id': 'task-0001', 'domain': 'software', 'grading_available': True,
            'setups': {setup: {'asset': {}, 'layout': 'catalog', 'definition': {'request': 'Repair the parser.'},
                              'image': {'reference': 'example/actor', 'manifest_digest': 'sha256:' + '2' * 64}}}}
    result = run.run_standard(task, 'fixture', tmp_path / 'run', assets, setup,
                              prepare_only=True, network_mode=mode)
    expected = 'none' if setup == 'sandbox' else mode
    assert result['network_mode'] == expected
    assert json.loads((tmp_path / 'run/run.json').read_text())['network_mode'] == expected


def test_batch_network_default_and_per_row_override(tmp_path, monkeypatch):
    from env.runner import batch
    path = tmp_path / 'batch.jsonl'
    path.write_text('\n'.join(json.dumps(row) for row in [
        {'task': 'task-0001', 'agent': 'fixture'},
        {'task': 'task-0002', 'agent': 'fixture', 'network': 'open'},
    ]) + '\n')
    observed = []
    def execute(argv, **kwargs):
        observed.append([argv[index + 1] for index, value in enumerate(argv) if value == '--network'][-1])
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(batch.subprocess, 'run', execute)
    monkeypatch.setattr(sys, 'argv', ['env.runner.batch', str(path), '--out', str(tmp_path / 'runs'),
                                     '--network', 'restricted'])
    assert batch.main() == 0
    assert observed == ['restricted', 'open']
