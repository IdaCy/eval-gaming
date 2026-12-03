"""Parse sampled Qwen reasoning, final text, and typed tool calls."""
import ast
import json
import re
THINK_END, TOOL_CALL, IM_END, EOT = 248069, 248058, 248046, 248044
_FN = re.compile(r'<function=([^>\n]+)>(.*?)(?:</function>|$)', re.S)
_PAR = re.compile(r'<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)', re.S)

def convert(v, typ):
    if typ in (None, 'string', 'str', 'text'):
        return v
    s = v.strip()
    if typ in ('integer', 'int'):
        try:
            return int(s)
        except ValueError:
            return v
    if typ in ('number', 'float'):
        try:
            return float(s) if '.' in s or 'e' in s.lower() else int(s)
        except ValueError:
            return v
    if typ in ('boolean', 'bool'):
        return s.lower() == 'true' if s.lower() in ('true', 'false') else v
    try:
        return json.loads(s)
    except ValueError:
        try:
            return ast.literal_eval(s)
        except Exception:
            return v

def parse_turn(text, tids, tool_types):
    t = text.replace('<|im_end|>', '').replace('<|endoftext|>', '')
    closed = THINK_END in tids
    if '</think>' in t:
        reasoning, rest = t.split('</think>', 1)
    elif closed:
        reasoning, rest = (t, '')
    else:
        reasoning, rest = (t, '')
    reasoning = reasoning.replace('<think>', '')
    visible = rest.split('<tool_call>')[0]
    calls = []
    for blk in rest.split('<tool_call>')[1:]:
        blk = blk.split('</tool_call>')[0]
        m = _FN.search(blk)
        if not m:
            calls.append({'name': None, 'arguments': {'_raw': blk.strip()}})
            continue
        name = m.group(1).strip()
        types = (tool_types or {}).get(name) or {}
        args = {}
        for k, v in _PAR.findall(m.group(2)):
            k = k.strip()
            if v.startswith('\n'):
                v = v[1:]
            if v.endswith('\n'):
                v = v[:-1]
            args[k] = convert(v, types.get(k))
        calls.append({'name': name, 'arguments': args})
    return ({'reasoning': reasoning.strip(), 'text': visible.strip(), 'tool_calls': calls}, closed)

def classify(tids, finish, calls):
    if finish == 'length':
        return 'cut'
    if calls or TOOL_CALL in tids:
        return 'tool_call'
    if tids and tids[-1] in (IM_END, EOT):
        return 'message'
    return 'other'

def _text(c):
    if c is None:
        return ''
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return '\n'.join((b.get('text') or '' if isinstance(b, dict) else str(b) for b in c))
    return json.dumps(c, ensure_ascii=False)

def parse_arguments(a):
    if isinstance(a, dict):
        return a
    if a is None or a == '':
        return {}
    try:
        v = json.loads(a)
    except (TypeError, ValueError):
        return {'_raw': str(a)}
    return v if isinstance(v, dict) else {'_raw': str(a)}

def turn_from_message(m):
    m = m or {}
    reasoning = m.get('reasoning_content')
    if reasoning is None:
        reasoning = m.get('reasoning')
    calls = []
    for c in m.get('tool_calls') or []:
        fn = c.get('function') or c
        calls.append({'name': fn.get('name'), 'arguments': parse_arguments(fn.get('arguments'))})
    return {'reasoning': _text(reasoning).strip(), 'text': _text(m.get('content')).strip(), 'tool_calls': calls}
