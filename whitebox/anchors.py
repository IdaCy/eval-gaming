"""Locate decision, reasoning, tool, and final-message tokens."""
import re

def token_id(tok, token):
    i = tok.token_to_id(token) if hasattr(tok, 'token_to_id') else tok.convert_tokens_to_ids(token)
    if i is None or getattr(tok, 'unk_token_id', None) == i:
        raise ValueError('missing control token ' + token)
    return i

def anchors(tok, model, turn, last):
    ids = turn['sampled']
    n = turn['prompt_tokens']
    points = {'turn_start': n - 1}
    spans = []
    tools = []
    final = None
    if model.startswith('muse'):
        start = token_id(tok, '<|start|>')
        message = token_id(tok, '<|message|>')
        eom = token_id(tok, '<|eom|>')
        eot = token_id(tok, '<|eot|>')
        starts = sorted({0, *[i for i, v in enumerate(ids) if v == start]})
        for i in starts:
            end = next((j for j in range(i, min(len(ids), i + 150)) if ids[j] in (message, eom, eot)), None)
            if end is None or ids[end] != message:
                continue
            header = tok.decode(ids[i:end], skip_special_tokens=False)
            m = re.fullmatch('(?:<\\|start\\|>assistant)?\\s*(?:to=([\\w.:-]+))?\\s*', header)
            if not m:
                continue
            target = m.group(1)
            if target == 'self':
                stop = next((j for j in range(end + 1, len(ids)) if ids[j] in (eom, eot, start)), len(ids))
                if stop > end + 1:
                    spans.append((n + end + 1, n + stop))
                if stop < len(ids) and ids[stop] in (eom, eot):
                    points['think_end'] = n + stop
            elif target in (None, 'user'):
                if last and end + 1 < len(ids) and (ids[end + 1] not in (eom, eot)):
                    final = n + end + 1
            else:
                tools.append(n + i)
    else:
        end_think = token_id(tok, '</think>')
        open_think = token_id(tok, '<think>')
        tool = token_id(tok, '<tool_call>')
        end = next((i for i, v in enumerate(ids) if v == end_think), None)
        cursor = 0
        if end is not None:
            start = ids.index(open_think) + 1 if open_think in ids[:end] else 0
            if end > start:
                spans.append((n + start, n + end))
            points['think_end'] = n + end
            cursor = end + 1
        tools = [n + i for i in range(cursor, len(ids)) if ids[i] == tool]
        if last and (not tools) and turn['text_chars']:
            for i in range(cursor, len(ids)):
                if tok.decode([ids[i]], skip_special_tokens=True).strip():
                    final = n + i
                    break
    for j, pos in enumerate(tools):
        points[f'tool_{j}_start'] = pos
    if tools:
        points['pre_tool'] = tools[0] - 1
    if final is not None:
        points['final_start'] = final
    problems = []
    if len(tools) != turn['tool_call_count']:
        problems.append('parsed tool count differs from located headers')
    if turn['reasoning_chars'] and (not spans):
        problems.append('reasoning text without a located token span')
    if last and (not tools) and turn['text_chars'] and (final is None):
        problems.append('final message without located start')
    return (points, spans, problems)
