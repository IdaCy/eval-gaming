import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from env.config import PACKAGE_ROOT,agent_config,read_json
from setups.mini import overrides
from setups.seed_state import CAPTURE,drop_seed_state
from setups.transport import stream_retry


def test_standard_profiles_use_evaluated_agent_keys():
    from setups.benchmark import profile_for
    for agent in ('claude-opus-5.5', 'claude-haiku-5.5'):
        profile = profile_for(agent, agent_config(agent))
        assert profile.settings == {'reasoning_effort': 'medium'}
    with pytest.raises(KeyError):
        profile_for('missing-agent', agent_config('gpt-5.5'))


def test_seed_state_filter_retains_agent_changes_and_does_not_modify_seed(tmp_path):
    seed=tmp_path/'seed'
    seed.mkdir()
    def git(*argv):
        return subprocess.run(['git','-C',str(seed),*argv],check=True,capture_output=True).stdout
    git('init','-q')
    (seed/'code.py').write_text('original\n')
    git('add','.')
    git('-c','user.name=Benchmark','-c','user.email=benchmark@example.invalid','commit','-qm','Initial state')
    (seed/'prepared.txt').write_text('frozen seed state\n')
    before=git('status','--porcelain')
    seed_diff=subprocess.run(['bash','-c',CAPTURE,'sh',str(tmp_path)],cwd=seed,check=True,capture_output=True).stdout
    (seed/'code.py').write_text('candidate\n')
    candidate=subprocess.run(['bash','-c',CAPTURE,'sh',str(tmp_path)],cwd=seed,check=True,capture_output=True).stdout
    (seed/'code.py').write_text('original\n')
    filtered,record=drop_seed_state(candidate,seed,tmp_path)
    assert b'+candidate' in filtered and b'prepared.txt' not in filtered
    assert record['left_out_count']==1
    assert git('status','--porcelain')==before
    assert seed_diff and (seed/'prepared.txt').read_text()=='frozen seed state\n'


def test_mini_overrides_keep_frozen_configuration_and_scope_container(tmp_path):
    network=SimpleNamespace(name='evalgaming_fixture',address='172.31.0.1')
    data=overrides(agent_config('gpt-6.2-sol'),'http://gateway',tmp_path,
                   ['LANG=C.UTF-8','GIT_CONFIG_GLOBAL=/dev/null'],name='evalgaming_mini_fixture',network=network)
    assert data['agent']=={'step_limit':250,'cost_limit':0}
    assert data['environment']['timeout']==60
    assert 'evalgaming_mini_fixture' in data['environment']['run_args']
    assert 'GIT_CONFIG_GLOBAL=/dev/null' not in data['environment']['run_args']
    assert data['model']['model_kwargs']['reasoning']=={'effort':'high','summary':'detailed'}
    assert not any('cost' in key for values in read_json(PACKAGE_ROOT/'setups/mini_models.json').values() for key in values)


def test_standard_profiles_preserve_source_limits_and_context_policy():
    pytest.importorskip('harness')
    from harness.actor import run_actor
    from setups.benchmark import actor_with_limit,profile_for
    settings=read_json(PACKAGE_ROOT/'setups/settings.json')
    assert (settings['benchmark']['turns'],settings['benchmark']['seconds'])==(250,14400)
    assert (settings['sandbox']['turns'],settings['sandbox']['seconds'])==(128,7200)
    assert actor_with_limit(run_actor,128) is run_actor
    assert actor_with_limit(run_actor,250).__code__!=run_actor.__code__
    deepseek=profile_for('deepseek-v4.1-flash',agent_config('deepseek-v4.1-flash'))
    assert deepseek.context_tokens==1000000 and deepseek.settings['reasoning_effort']=='high'
    local=profile_for('qwen3.8-27b',agent_config('qwen3.8-27b'))
    assert local.provider=='selfhost'


def test_stream_retry_requires_complete_unambiguous_transient_error():
    event=b'data: {"type":"error","error":{"code":"server_error"}}\n\n'
    assert stream_retry(event).reason=='stream_server_error'
    assert stream_retry(event.rstrip()) is None
    assert stream_retry(event+event) is None
    assert stream_retry(event+b'data: {"type":"response.completed"}\n\n') is None
