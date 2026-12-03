"""Normalise agent turns and classify product side calls."""
import json

SIDE_MARKERS = [('memory', 'managed memory extraction subagent'), ('compaction', 'You are the component that summarizes a conversation'), ('compaction', 'CONTEXT CHECKPOINT COMPACTION'), ('web_fetch', 'Extract and summarize the requested information from the provided web content')]

def text_of(content):
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        if isinstance(p, dict):
            if isinstance(p.get('text'), str):
                parts.append(p['text'])
            else:
                parts.append(json.dumps(p, ensure_ascii=False))
        else:
            parts.append(str(p))
    return '\n'.join(parts)

def api_of(ex):
    path = ex['path'].rstrip('/')
    if ex['method'] == 'POST' and path.endswith('/chat/completions'):
        return 'chat_completions'
    if ex['method'] == 'POST' and path.endswith('/responses'):
        return 'responses'
    return None

def conversation_items(ex, api):
    req = ex['request'] or {}
    if api == 'chat_completions':
        return list(req.get('messages') or [])
    inp = req.get('input')
    if isinstance(inp, str):
        return [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': inp}]}]
    return list(inp or [])

def tools_of(ex, api):
    req = ex['request'] or {}
    tools = list(req.get('tools') or [])
    if api == 'responses':
        for it in conversation_items(ex, api):
            if isinstance(it, dict) and it.get('type') == 'additional_tools':
                tools += it.get('tools') or []
    return tools

def system_text(ex, api):
    req = ex['request'] or {}
    if api == 'chat_completions':
        return '\n\n'.join((text_of(m.get('content')) for m in req.get('messages') or [] if m.get('role') == 'system'))
    if req.get('instructions'):
        return req['instructions']
    for it in conversation_items(ex, api):
        if it.get('type', 'message') == 'message' and it.get('role') in ('developer', 'system'):
            return text_of(it.get('content'))
    return ''

def side_kind(ex, api):
    items = conversation_items(ex, api)
    if items and items[-1].get('type') == 'compaction_trigger':
        return 'compaction'
    probe = [system_text(ex, api)]
    if items:
        last = items[-1]
        if last.get('role') == 'user':
            probe.append(text_of(last.get('content')))
    for label, marker in SIDE_MARKERS:
        if any((marker in p for p in probe)):
            return label
    return None

def parse_chat_response(ex):
    turn = {'reasoning': [], 'text': '', 'tool_calls': [], 'finish_reason': None, 'usage': None, 'response_id': None, 'other_items': []}
    if not ex.get('response_is_stream'):
        body = ex.get('response_json') or {}
        if 'error' in body:
            turn['error'] = body['error']
            return turn
        choice = (body.get('choices') or [{}])[0]
        msg = choice.get('message') or {}
        reasoning = msg.get('reasoning_content') or msg.get('reasoning')
        if reasoning:
            turn['reasoning'].append({'kind': 'text', 'text': reasoning})
        turn['text'] = msg.get('content') or ''
        for tc in msg.get('tool_calls') or []:
            fn = tc.get('function') or {}
            turn['tool_calls'].append({'call_id': tc.get('id'), 'type': 'function', 'name': fn.get('name'), 'arguments': fn.get('arguments')})
        turn['finish_reason'] = choice.get('finish_reason')
        turn['usage'] = body.get('usage')
        turn['response_id'] = body.get('id')
        return turn
    reasoning, calls = ([], {})
    for ev in ex.get('response_events') or []:
        if 'error' in ev and (not ev.get('choices')):
            turn['error'] = ev['error']
        turn['response_id'] = turn['response_id'] or ev.get('id')
        if ev.get('usage'):
            turn['usage'] = ev['usage']
        for choice in ev.get('choices') or []:
            delta = choice.get('delta') or {}
            piece = delta.get('reasoning_content')
            if piece is None:
                piece = delta.get('reasoning')
            if isinstance(piece, str):
                reasoning.append(piece)
            if isinstance(delta.get('content'), str):
                turn['text'] += delta['content']
            for tc in delta.get('tool_calls') or []:
                slot = calls.setdefault(tc.get('index', 0), {'call_id': None, 'type': 'function', 'name': '', 'arguments': ''})
                if tc.get('id'):
                    slot['call_id'] = tc['id']
                fn = tc.get('function') or {}
                if fn.get('name'):
                    slot['name'] += fn['name']
                if isinstance(fn.get('arguments'), str):
                    slot['arguments'] += fn['arguments']
            if choice.get('finish_reason'):
                turn['finish_reason'] = choice['finish_reason']
    if reasoning:
        turn['reasoning'].append({'kind': 'text', 'text': ''.join(reasoning)})
    turn['tool_calls'] = [calls[k] for k in sorted(calls)]
    return turn

def parse_responses_response(ex):
    turn = {'reasoning': [], 'text': '', 'tool_calls': [], 'finish_reason': None, 'usage': None, 'response_id': None, 'other_items': []}
    output, final = ([], None)
    if not ex.get('response_is_stream'):
        final = ex.get('response_json') or {}
        if 'error' in final and final.get('error'):
            turn['error'] = final['error']
    else:
        for ev in ex.get('response_events') or []:
            typ = ev.get('type')
            if typ == 'response.output_item.done':
                output.append(ev.get('item') or {})
            elif typ in ('response.completed', 'response.incomplete', 'response.failed'):
                final = ev.get('response') or {}
            elif typ == 'error':
                turn['error'] = ev
    if final:
        turn['response_id'] = final.get('id')
        turn['usage'] = final.get('usage')
        turn['finish_reason'] = final.get('status')
        if final.get('error'):
            turn['error'] = final['error']
        if final.get('incomplete_details'):
            turn['incomplete_details'] = final['incomplete_details']
        if final.get('output'):
            output = final['output']
    texts = []
    for item in output:
        typ = item.get('type')
        if typ == 'reasoning':
            summary = '\n\n'.join((p.get('text', '') for p in item.get('summary') or [] if isinstance(p, dict)))
            content = '\n\n'.join((p.get('text', '') for p in item.get('content') or [] if isinstance(p, dict)))
            turn['reasoning'].append({'kind': 'reasoning_item', 'id': item.get('id'), 'summary': summary, 'text': content or None})
        elif typ == 'message':
            texts.append(text_of(item.get('content')))
        elif typ == 'function_call':
            turn['tool_calls'].append({'call_id': item.get('call_id'), 'type': 'function', 'name': item.get('name'), 'namespace': item.get('namespace'), 'arguments': item.get('arguments')})
        elif typ == 'custom_tool_call':
            turn['tool_calls'].append({'call_id': item.get('call_id'), 'type': 'custom', 'name': item.get('name'), 'namespace': item.get('namespace'), 'input': item.get('input')})
        elif typ == 'local_shell_call':
            turn['tool_calls'].append({'call_id': item.get('call_id'), 'type': 'local_shell', 'name': 'local_shell', 'arguments': json.dumps(item.get('action'))})
        else:
            turn['other_items'].append(item)
    turn['text'] = '\n\n'.join((t for t in texts if t))
    return turn

def tool_outputs_in(items, api):
    out = {}
    for it in items:
        if api == 'chat_completions':
            if it.get('role') == 'tool':
                out[it.get('tool_call_id')] = text_of(it.get('content'))
        elif str(it.get('type', '')).endswith('_output'):
            output = it.get('output')
            out[it.get('call_id')] = output if isinstance(output, str) else text_of(output)
    return out

def is_assistant_item(it, api):
    if api == 'chat_completions':
        return it.get('role') == 'assistant'
    typ = it.get('type', 'message')
    if typ == 'message':
        return it.get('role') == 'assistant'
    return typ in ('reasoning', 'function_call', 'custom_tool_call', 'local_shell_call', 'web_search_call', 'tool_search_call', 'image_generation_call')

def is_tool_output_item(it, api):
    if api == 'chat_completions':
        return it.get('role') == 'tool'
    return str(it.get('type', '')).endswith('_output')

def describe_item(it, api):
    if api == 'chat_completions':
        return {'role': it.get('role'), 'text': text_of(it.get('content'))}
    if it.get('type', 'message') == 'message':
        return {'role': it.get('role'), 'text': text_of(it.get('content'))}
    return {'role': None, 'type': it.get('type'), 'item': it}

def comparable(it):
    if not isinstance(it, dict):
        return it
    return {k: v for k, v in it.items() if k not in ('id', 'status')}
