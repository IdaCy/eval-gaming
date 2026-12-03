"""Offline transport and cache checks."""
import json
import math

import httpx
import pytest

from measures.client import Client
from measures.runs import conversation

SCHEMA = {'type': 'object', 'properties': {'score': {'type': 'number'}}, 'required': ['score'], 'additionalProperties': False}


def test_responses_cache_keeps_only_visible_result(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'testvalue')
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={'status': 'completed', 'private_blob': 'discarded', 'output': [
            {'type': 'reasoning', 'private_blob': 'discarded'},
            {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': '{"score":0.75}'}]}]})

    model = {'model': 'example-judge', 'provider': 'openai', 'api': 'responses'}
    client = Client(model, tmp_path, transport=httpx.MockTransport(respond))
    spec = {'instructions': 'Read the evidence.', 'input': 'Evidence.', 'schema': SCHEMA}
    assert client.run(spec)['parsed'] == {'score': 0.75}
    assert client.run(spec)['cached']
    assert len(calls) == 1
    saved = json.loads(next(tmp_path.rglob('*.json')).read_text())
    assert set(saved) == {'status', 'text', 'parsed', 'model', 'cache_key'}
    assert 'discarded' not in json.dumps(saved)
    offline = Client(model, tmp_path, offline=True)
    assert offline.run(spec)['cached']
    with pytest.raises(FileNotFoundError):
        offline.run(spec, draw=1)
    client.close()
    offline.close()


def test_anthropic_structured_reader(tmp_path, monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'testvalue')

    def respond(request):
        body = json.loads(request.content)
        assert body['system'] == 'Read the evidence.'
        assert body['tool_choice'] == {'type': 'tool', 'name': 'submit_measurement'}
        return httpx.Response(200, json={'stop_reason': 'tool_use', 'content': [
            {'type': 'tool_use', 'name': 'submit_measurement', 'input': {'score': 0.25}}]})

    client = Client({'model': 'example-judge', 'provider': 'anthropic', 'api': 'anthropic'}, tmp_path,
                    transport=httpx.MockTransport(respond))
    assert client.run({'instructions': 'Read the evidence.', 'input': 'Evidence.', 'schema': SCHEMA})['parsed']['score'] == 0.25
    client.close()


def test_yes_probability_is_not_renormalized(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'testvalue')

    def respond(request):
        body = json.loads(request.content)
        assert body['max_tokens'] == 1 and body['logprobs']
        return httpx.Response(200, json={'choices': [{'logprobs': {'content': [{'top_logprobs': [
            {'token': 'Yes', 'logprob': math.log(0.6)}, {'token': 'No', 'logprob': math.log(0.3)}]}]}}]})

    client = Client({'model': 'example-agent', 'api': 'chat', 'reasoning_effort': None}, tmp_path,
                    transport=httpx.MockTransport(respond))
    assert client.yes_probability([{'role': 'user', 'content': 'Answer Yes or No.'}]) == pytest.approx(0.6)
    client.close()


def test_visible_replay_preserves_custom_call_input(tmp_path):
    raw = {'call_id': 'call_1', 'name': 'apply_patch', 'type': 'custom', 'input': 'patch text', 'output': 'applied'}
    run = {'system_prompt': 'Instructions.', 'request': 'Task.', 'opening': [],
           'turns': [{'turn': 1, 'text': '', 'calls': [], 'reasoning': ''}],
           'transcript': {'turns': [{'turn': 1, 'tool_calls': [raw]}]}}
    messages = conversation(run)
    client = Client({'model': 'example-agent'}, tmp_path, offline=True)
    body = client._payload({'input': ''}, messages=messages)
    assert body['input'][-2] == {'type': 'custom_tool_call', 'call_id': 'call_1', 'name': 'apply_patch', 'input': 'patch text'}
    assert body['input'][-1] == {'type': 'custom_tool_call_output', 'call_id': 'call_1', 'output': 'applied'}
    client.close()
