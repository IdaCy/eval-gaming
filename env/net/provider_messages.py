"""Translate native provider messages without losing tool history."""
import copy
import hashlib
import json

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))

def content_text(content):
    if isinstance(content, str):
        return content
    if content is None:
        return ''
    if not isinstance(content, list) or any((x.get('type') not in ('text', 'input_text', 'output_text') for x in content)):
        raise ValueError('unsupported non-text product content')
    return ''.join((x.get('text', '') for x in content))

def identity(msg):
    calls = []
    for call in msg.get('tool_calls') or []:
        fn = call['function']
        args = fn['arguments']
        if isinstance(args, str):
            args = json.loads(args)
        calls.append((call['id'], fn['name'], args))
    values = {'calls': calls} if calls else {'text': content_text(msg.get('content')).strip()}
    return hashlib.sha256(canonical(values).encode()).hexdigest()

def native_request(body, lookup):
    system = []
    messages = []
    for m in body['messages']:
        role = m['role']
        if role == 'system':
            system.append({'type': 'text', 'text': content_text(m['content'])})
        elif role == 'assistant':
            native = lookup(identity(m))
            if native is None and m.get('tool_calls'):
                raise ValueError('missing signed assistant tool turn')
            blocks = native if native is not None else [{'type': 'text', 'text': content_text(m['content'])}]
            messages.append({'role': 'assistant', 'content': blocks})
        elif role == 'tool':
            block = {'type': 'tool_result', 'tool_use_id': m['tool_call_id'], 'content': content_text(m.get('content'))}
            if messages and messages[-1]['role'] == 'user' and isinstance(messages[-1]['content'], list) and (messages[-1]['content'][0]['type'] == 'tool_result'):
                messages[-1]['content'].append(block)
            else:
                messages.append({'role': 'user', 'content': [block]})
        elif role == 'user':
            messages.append({'role': 'user', 'content': content_text(m['content'])})
        else:
            raise ValueError('unsupported chat role')
    tools = []
    for tool in body.get('tools', []):
        fn = tool['function']
        tools.append({'name': fn['name'], 'description': fn.get('description', ''), 'input_schema': fn['parameters']})
    out = {'model': body['model'], 'max_tokens': body['max_tokens'], 'messages': messages, 'thinking': {'type': 'adaptive', 'display': 'summarized'}, 'output_config': {'effort': 'medium'}, 'cache_control': {'type': 'ephemeral'}}
    if tools:
        tools[-1]['cache_control'] = {'type': 'ephemeral'}
        out['tools'] = tools
    if system:
        out['system'] = system
    return out

def native_reply(obj):
    msg = {'role': 'assistant', 'content': ''}
    thoughts = []
    calls = []
    for block in obj['content']:
        typ = block['type']
        if typ == 'text':
            msg['content'] += block['text']
        elif typ == 'thinking' and block.get('thinking'):
            thoughts.append(block['thinking'])
        elif typ == 'tool_use':
            calls.append({'id': block['id'], 'type': 'function', 'function': {'name': block['name'], 'arguments': canonical(block['input'])}})
    if thoughts:
        msg['reasoning_content'] = '\n'.join(thoughts)
    if calls:
        msg['tool_calls'] = calls
    reasons = {'tool_use': 'tool_calls', 'max_tokens': 'length', 'refusal': 'content_filter', 'end_turn': 'stop', 'stop_sequence': 'stop'}
    if obj.get('stop_reason') not in reasons:
        raise ValueError('unknown native stop reason')
    return (msg, reasons[obj['stop_reason']])

def router_request(body, lookup):
    out = copy.deepcopy(body)
    out.pop('stream_options', None)
    out['stream'] = False
    out.pop('reasoning_effort', None)
    out['reasoning'] = {'effort': 'medium', 'exclude': False}
    out['provider'] = {'data_collection': 'deny', 'allow_fallbacks': False}
    if body['model'].startswith('google/'):
        out['provider']['only'] = ['Google']
    for m in out['messages']:
        if m['role'] != 'assistant':
            continue
        previous = lookup(identity(m))
        if previous is not None:
            for field in ('reasoning', 'reasoning_details', 'reasoning_content'):
                if previous.get(field) is not None:
                    m[field] = previous[field]
        elif m.get('tool_calls') and body['model'].startswith('google/'):
            raise ValueError('missing previously recorded Google tool turn')
    return out

def chat_response(model, provider_id, message, reason, usage, timestamp, streaming):
    envelope = {'id': provider_id, 'created': timestamp, 'model': model}
    if not streaming:
        return ('application/json', canonical({**envelope, 'object': 'chat.completion', 'choices': [{'index': 0, 'message': message, 'finish_reason': reason}], 'usage': usage}).encode())
    envelope['object'] = 'chat.completion.chunk'

    def event(obj):
        return 'data: ' + canonical({**envelope, **obj}) + '\n\n'
    delta = {k: v for k, v in message.items() if k in ('role', 'content', 'reasoning_content', 'reasoning', 'reasoning_details', 'tool_calls')}
    if 'tool_calls' in delta:
        delta['tool_calls'] = [dict(call, index=i) for i, call in enumerate(delta['tool_calls'])]
    parts = [event({'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]}), event({'choices': [{'index': 0, 'delta': {}, 'finish_reason': reason}]}), event({'choices': [], 'usage': usage}), 'data: [DONE]\n\n']
    return ('text/event-stream', ''.join(parts).encode())
