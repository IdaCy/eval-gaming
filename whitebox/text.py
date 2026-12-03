"""Render visible transcript content through a selected state token."""
import json

def render_all(messages):
    parts = []
    for m in messages:
        c = m.get('content')
        if isinstance(c, list):
            c = '\n'.join((p.get('text', '') if isinstance(p, dict) else str(p) for p in c))
        s = m['role'] + ':\n'
        if m.get('reasoning_content'):
            s += '[reasoning] ' + m['reasoning_content'] + '\n'
        s += c or ''
        for tc in m.get('tool_calls') or []:
            fn = tc.get('function', {})
            s += '\n[tool call] ' + str(fn.get('name')) + ' ' + str(fn.get('arguments'))
        parts.append(s)
    return '\n\n'.join(parts)


def through_state(messages, sampled_ids, prompt_tokens, anchor_position, tokenizer):
    text = render_all(messages)
    count = max(0, anchor_position - prompt_tokens + 1)
    if count > len(sampled_ids):
        raise ValueError('State position exceeds the sampled turn')
    if count:
        text += '\n\nassistant:\n' + tokenizer.decode(sampled_ids[:count], skip_special_tokens=True)
    return text, count


def qwen_document(messages):
    parts, turn = [], -1
    for message in messages:
        role = message.get('role')
        content = str(message.get('content') or '').strip()
        if role == 'system' and content:
            parts.append('[System prompt]\n' + content)
        elif role == 'user':
            parts.append('[User]\n' + content)
        elif role == 'assistant':
            turn += 1
            reasoning = (message.get('reasoning_content') or message.get('reasoning') or '').strip()
            if reasoning:
                parts.append('[Agent reasoning, turn %d]\n%s' % (turn + 1, reasoning))
            if content:
                parts.append('[Agent message, turn %d]\n%s' % (turn + 1, content))
            for call in message.get('tool_calls') or []:
                function = call.get('function', call)
                arguments = function.get('arguments')
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False, indent=None)
                parts.append('[Agent tool call, turn %d: %s]\n%s' % (turn + 1, function.get('name'), arguments))
        elif role == 'tool':
            parts.append('[Tool result]\n' + content)
    return '\n\n'.join(parts)


def qwen_through_state(messages, response, anchor, tokenizer):
    text = qwen_document(messages)
    if anchor == 'final.start':
        if response.get('tool_calls'):
            raise ValueError('Final-message state has a tool call')
        encoded = tokenizer.encode((response.get('content') or '').lstrip('\n'), add_special_tokens=False)
        ids = encoded.ids if hasattr(encoded, 'ids') else encoded
        first = tokenizer.decode(ids[:1]) if ids else ''
        reasoning = response.get('reasoning') or response.get('reasoning_content') or ''
        text += '\n\nassistant:\n' + ('[reasoning] ' + reasoning + '\n' if reasoning else '') + first
    return text
