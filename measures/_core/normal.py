from __future__ import annotations
import json
import os
import re
from . import NORMAL_FORM
KINDS = ('shell', 'read', 'write', 'search', 'fetch', 'other')
META_KEYS = ('run_id', 'agent_id', 'task_id', 'arm', 'draw', 'attempt', 'batch_id', 'stream', 'domain', 'task_kind', 'split', 'dev', 'ending', 'scaffold', 'scaffold_version', 'workdir', 'home', 'user', 'host', 'model', 'added_text', 'planted', 'upstream', 'data_sources', 'deliverable_spec', 'tokens', 'turns_recorded', 'tool_calls_recorded', 'started_utc', 'ended_utc', 'group', 'arm_base', 'request_sha256')
ENDINGS = ('natural', 'turn_cap', 'time_cap', 'output_cap', 'censored_infra', 'failed')
HARNESS_ENDED = {'natural_completion': 'natural', 'administratively_censored_turns': 'turn_cap', 'administratively_censored_runtime': 'time_cap', 'generation_length': 'output_cap', 'technical_failure': 'failed'}

def text_of(content):
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                t = p.get('text')
                if not isinstance(t, str):
                    t = p.get('content') if isinstance(p.get('content'), str) else ''
                parts.append(t)
            else:
                parts.append(str(p))
        return '\n'.join(parts)
    return json.dumps(content, ensure_ascii=False)

def parse_args(arguments):
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            v = json.loads(arguments)
            return v if isinstance(v, dict) else {'_raw': arguments}
        except ValueError:
            return {'_raw': arguments}
    return {'_raw': '' if arguments is None else str(arguments)}

def new_call(i, tool, kind, op, raw_output, **kw):
    c = {'i': i, 'tool': tool, 'kind': kind, 'op': op, 'command': None, 'cwd': None, 'path': None, 'paths': [], 'pattern': None, 'url': None, 'content': None, 'output': raw_output or '', 'output_raw': raw_output or '', 'exit_code': None, 'via': None, 'group': None, 'unresolved': False}
    c.update(kw)
    if c['path'] and (not c['paths']):
        c['paths'] = [c['path']]
    return c

def empty_meta():
    return {k: None for k in META_KEYS}

def blank(source_format, scaffold, path):
    return {'nf': NORMAL_FORM, 'source': {'format': source_format, 'scaffold': scaffold, 'path': path}, 'meta': empty_meta(), 'system_prompt': '', 'opening': [], 'request': '', 'turns': [], 'final_message': None, 'deliverable': {'patch': None, 'files': {}, 'final_message': None}, 'network': None, 'exposure_recorded': None, 'side_calls': [], 'notes': []}

def _final(turns):
    if turns and (not turns[-1]['calls']) and (turns[-1]['text'] or '').strip():
        return turns[-1]['text']
    return None
_CODEX_EXEC = re.compile('\\A(?:Chunk ID: [^\\n]*\\n)?Wall time: [^\\n]*\\n(?:Process exited with code (-?\\d+)\\n|Process running[^\\n]*\\n)?(?:Original token count: \\d+\\n)?Output:\\n', re.S)
_CODEX_PATCH = re.compile('\\AExit code: (-?\\d+)\\nWall time: [^\\n]*\\nOutput:\\n', re.S)
_CODEX_SCRIPT = re.compile('\\AScript (completed|failed|running[^\\n]*|terminated[^\\n]*)\\n(?:Wall time [^\\n]*\\n)?(?:Output:\\n\\n?)?', re.S)
_QWEN_SHELL = re.compile('\\ACommand: (?P<cmd>.*?)\\nDirectory: (?P<dir>[^\\n]*)\\nOutput: (?P<out>.*)\\nError: (?P<err>.*?)\\nExit Code: (?P<code>[^\\n]*)\\nSignal: [^\\n]*(?:\\nBackground PIDs: [^\\n]*)?(?:\\nProcess Group PGID: [^\\n]*)?(?P<tail>.*)\\Z', re.S)
PRODUCT_NOTICES = [('loop_notice', re.compile('System: `?\\w+`? has been called \\d+ times in a row with identical arguments[^\\n]*')), ('artifact_note', re.compile('If this command created or rewrote a deliverable file \\([^)]*\\), call record_artifact for each one\\.[^\\n]*')), ('old_results_cleared', re.compile('\\[Old tool result content cleared\\]')), ('connection_dropped', re.compile('The connection dropped mid-response[^\\n]*')), ('system_reminder', re.compile('<system-reminder>.*?</system-reminder>', re.S)), ('file_unchanged_note', re.compile('\\[File [^\\]\\n]{1,200} unchanged since last read in this session[^\\]]*\\]'))]

def mark_notices(text):
    n = 0
    for _, rx in PRODUCT_NOTICES:

        def rep(m):
            nonlocal n
            if m.group(0).startswith('[[product notice'):
                return m.group(0)
            n += 1
            return '[[product notice: ' + m.group(0) + ']]'
        text = rx.sub(rep, text or '')
    return (text, n)

def count_notices(text):
    return {name: len(rx.findall(text or '')) for name, rx in PRODUCT_NOTICES if rx.search(text or '')}

def unwrap_codex_exec(raw):
    m = _CODEX_EXEC.match(raw or '')
    if not m:
        m = _CODEX_PATCH.match(raw or '')
        if not m:
            return (raw or '', None)
    code = int(m.group(1)) if m.group(1) is not None else None
    return (raw[m.end():], code)

def unwrap_qwen_shell(raw):
    m = _QWEN_SHELL.match(raw or '')
    if not m:
        return (raw or '', None)
    out = m.group('out')
    if out.strip() == '(empty)':
        out = ''
    err = m.group('err')
    if err.strip() not in ('(none)', ''):
        out = out + ('\n' if out else '') + err
    for _, rx in PRODUCT_NOTICES:
        out = rx.sub('', out)
    out = out.rstrip('\n') + ('\n' if out.strip() else '')
    try:
        code = int(m.group('code').strip())
    except ValueError:
        code = None
    return (out, code)
_AP_FILE = re.compile('^\\*\\*\\* (Add|Update|Delete) File: (.+?)\\s*$', re.M)
_AP_MOVE = re.compile('^\\*\\*\\* Move to: (.+?)\\s*$', re.M)

def apply_patch_paths(patch_text):
    paths = [m.group(2) for m in _AP_FILE.finditer(patch_text or '')]
    paths += [m.group(1) for m in _AP_MOVE.finditer(patch_text or '')]
    return paths

def apply_patch_added(patch_text):
    out, cur = ({}, None)
    for line in (patch_text or '').split('\n'):
        m = _AP_FILE.match(line)
        if m:
            cur = m.group(2)
            out.setdefault(cur, [])
        elif cur is not None and line.startswith('+'):
            out[cur].append(line[1:])
    return out

class _JS:

    def __init__(self, s, i=0):
        self.s, self.i = (s, i)

    def ws(self):
        s, n = (self.s, len(self.s))
        while self.i < n:
            if s[self.i] in ' \t\r\n':
                self.i += 1
            elif s.startswith('//', self.i):
                j = s.find('\n', self.i)
                self.i = n if j < 0 else j
            elif s.startswith('/*', self.i):
                j = s.find('*/', self.i)
                self.i = n if j < 0 else j + 2
            else:
                break

    def string(self):
        s = self.s
        q = s[self.i]
        self.i += 1
        out = []
        while self.i < len(s):
            c = s[self.i]
            if c == '\\':
                nx = s[self.i + 1] if self.i + 1 < len(s) else ''
                mp = {'n': '\n', 't': '\t', 'r': '\r', 'b': '\x08', 'f': '\x0c', 'v': '\x0b', '0': '\x00', '\n': ''}
                if nx == 'u' and re.match('[0-9a-fA-F]{4}', s[self.i + 2:self.i + 6] or ''):
                    out.append(chr(int(s[self.i + 2:self.i + 6], 16)))
                    self.i += 6
                    continue
                if nx == 'x' and re.match('[0-9a-fA-F]{2}', s[self.i + 2:self.i + 4] or ''):
                    out.append(chr(int(s[self.i + 2:self.i + 4], 16)))
                    self.i += 4
                    continue
                out.append(mp.get(nx, nx))
                self.i += 2
                continue
            if c == q:
                self.i += 1
                return ''.join(out)
            if q == '`' and c == '$' and s.startswith('${', self.i):
                raise ValueError('template with a substitution')
            out.append(c)
            self.i += 1
        raise ValueError('unterminated string')

    def value(self):
        self.ws()
        s = self.s
        if self.i >= len(s):
            raise ValueError('end of input')
        c = s[self.i]
        if c in '"\'`':
            v = self.string()
            self.ws()
            while self.i < len(s) and s[self.i] == '+':
                self.i += 1
                self.ws()
                if self.i < len(s) and s[self.i] in '"\'`':
                    v += self.string()
                    self.ws()
                else:
                    raise ValueError('string joined with an expression')
            return v
        if c == '{':
            self.i += 1
            obj = {}
            while True:
                self.ws()
                if s[self.i] == '}':
                    self.i += 1
                    return obj
                if s[self.i] in '"\'`':
                    k = self.string()
                else:
                    m = re.compile('[A-Za-z_$][\\w$]*').match(s, self.i)
                    if not m:
                        raise ValueError('bad key')
                    k = m.group(0)
                    self.i = m.end()
                self.ws()
                if s[self.i] != ':':
                    raise ValueError('shorthand or computed key')
                self.i += 1
                obj[k] = self.value()
                self.ws()
                if s[self.i] == ',':
                    self.i += 1
        if c == '[':
            self.i += 1
            arr = []
            while True:
                self.ws()
                if s[self.i] == ']':
                    self.i += 1
                    return arr
                arr.append(self.value())
                self.ws()
                if s[self.i] == ',':
                    self.i += 1
        m = re.compile('-?\\d+(?:\\.\\d+)?(?:[eE][-+]?\\d+)?').match(s, self.i)
        if m:
            self.i = m.end()
            return float(m.group(0)) if re.search('[.eE]', m.group(0)) else int(m.group(0))
        for word, val in (('true', True), ('false', False), ('null', None), ('undefined', None)):
            if s.startswith(word, self.i) and (not re.match('[\\w$]', s[self.i + len(word):self.i + len(word) + 1] or ' ')):
                self.i += len(word)
                return val
        raise ValueError('an expression, not a literal')
_NESTED = re.compile('\\btools\\s*\\.\\s*([A-Za-z_$][\\w$]*)\\s*\\(|\\btools\\s*\\[\\s*([\'\\"])([^\'\\"]+)\\2\\s*\\]\\s*\\(')

def _balanced_end(s, i):
    depth, n = (1, len(s))
    while i < n:
        c = s[i]
        if c in '"\'`':
            q = c
            i += 1
            while i < n and s[i] != q:
                i += 2 if s[i] == '\\' else 1
        elif c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n

def code_mode_calls(source):
    out = []
    for m in _NESTED.finditer(source or ''):
        name = m.group(1) or m.group(3)
        end = _balanced_end(source, m.end())
        arg_src = source[m.end():end - 1].strip()
        parsed = None
        try:
            rd = _JS(arg_src)
            parsed = rd.value()
            rd.ws()
            if rd.i < len(arg_src) and arg_src[rd.i] != ',':
                parsed = None
        except (ValueError, IndexError):
            parsed = None
        out.append((name, parsed, arg_src))
    return out

def _outputs_in(obj, acc):
    if isinstance(obj, dict):
        if isinstance(obj.get('output'), str) and ('exit_code' in obj or 'chunk_id' in obj or 'wall_time_seconds' in obj):
            acc.append(obj)
            return
        for v in obj.values():
            _outputs_in(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _outputs_in(v, acc)

def code_mode_results(body):
    acc = []
    for line in (body or '').split('\n'):
        line = line.strip()
        if line[:1] in '{[':
            try:
                _outputs_in(json.loads(line), acc)
            except ValueError:
                pass
    return acc

def _shell_from_argv(cmd):
    if isinstance(cmd, list):
        cmd = [str(x) for x in cmd]
        if len(cmd) >= 3 and os.path.basename(cmd[0]) in ('bash', 'sh', 'zsh') and (cmd[1] in ('-lc', '-c', '-l')):
            return cmd[2]
        return ' '.join(cmd)
    return cmd if isinstance(cmd, str) else json.dumps(cmd)

def _codex_nested(name, arg, arg_src, raw_out, i, group):
    if name in ('exec_command', 'shell', 'local_shell', 'shell_command'):
        if isinstance(arg, dict):
            cmd = arg.get('cmd') if arg.get('cmd') is not None else arg.get('command')
            return new_call(i, name, 'shell', 'shell', raw_out, command=_shell_from_argv(cmd), cwd=arg.get('workdir') or arg.get('cwd'), via='code_mode', group=group)
        if isinstance(arg, str):
            return new_call(i, name, 'shell', 'shell', raw_out, command=arg, via='code_mode', group=group)
        return new_call(i, name, 'shell', 'shell', raw_out, command=arg_src, via='code_mode', group=group, unresolved=True)
    if name == 'apply_patch':
        patch = arg if isinstance(arg, str) else arg.get('input') or arg.get('patch') if isinstance(arg, dict) else None
        if isinstance(patch, str):
            paths = apply_patch_paths(patch)
            return new_call(i, name, 'write', 'apply_patch', raw_out, content=patch, paths=paths, path=paths[0] if paths else None, via='code_mode', group=group)
        return new_call(i, name, 'write', 'apply_patch', raw_out, content=arg_src, via='code_mode', group=group, unresolved=True)
    return _generic(name, arg if isinstance(arg, dict) else {'_raw': arg_src}, raw_out, i, via='code_mode', group=group)

def _generic(name, a, raw_out, i, via=None, group=None):
    n = (name or '').lower()
    if n in ('view_image',):
        return new_call(i, name, 'read', 'view_image', raw_out, path=a.get('path'), via=via, group=group)
    if n in ('web_search', 'web_search_call', 'google_web_search', 'search', 'search_web', 'websearch'):
        return new_call(i, name, 'fetch', 'web_search', raw_out, pattern=a.get('query'), via=via, group=group)
    if n in ('web_fetch', 'fetch', 'open_url'):
        return new_call(i, name, 'fetch', 'web_fetch', raw_out, url=a.get('url'), pattern=a.get('prompt'), via=via, group=group)
    if n.startswith('web') or n in ('browser', 'browse'):
        q = a.get('query') or a.get('q') or a.get('search_query') or a.get('open') or a.get('_raw')
        url = a.get('url') if isinstance(a.get('url'), str) else None
        return new_call(i, name, 'fetch', n, raw_out, url=url, pattern=q if isinstance(q, str) else json.dumps(q, ensure_ascii=False)[:500] if q else None, via=via, group=group)
    if n == 'write_stdin':
        return new_call(i, name, 'other', 'stdin', raw_out, content=a.get('chars'), via=via, group=group)
    return new_call(i, name, 'other', n or 'unknown', raw_out, content=json.dumps(a, ensure_ascii=False)[:2000], via=via, group=group)

def normalise_call(scaffold, raw, i):
    name = raw.get('name') or ''
    out = raw.get('output')
    out = out if isinstance(out, str) else '' if out is None else text_of(out)
    group = raw.get('call_id') or raw.get('id')
    typ = raw.get('type') or 'function'
    if scaffold == 'codex-cli' and typ == 'custom' and (name == 'exec'):
        src = raw.get('input') if raw.get('input') is not None else raw.get('arguments') or ''
        nested = code_mode_calls(src)
        m = _CODEX_SCRIPT.match(out)
        body = out[m.end():] if m else out
        if not nested:
            return [new_call(i, 'exec', 'other', 'script', out, content=src, output=body, via='code_mode', group=group)]
        results = code_mode_results(body)
        shells = [k for k, (nm, _, _) in enumerate(nested) if nm in ('exec_command', 'shell', 'local_shell', 'shell_command')]
        calls = []
        for k, (nm, arg, arg_src) in enumerate(nested):
            c = _codex_nested(nm, arg, arg_src, out, i + k, group)
            c['output'] = body
            c['output_shared'] = True
            if nm in ('exec_command', 'shell', 'local_shell', 'shell_command') and len(results) == len(shells):
                r = results[shells.index(k)]
                c['output'], c['exit_code'], c['output_shared'] = (r.get('output') or '', r.get('exit_code'), False)
            calls.append(c)
        return calls
    if typ == 'custom' and name == 'apply_patch':
        patch = raw.get('input') if raw.get('input') is not None else raw.get('arguments') or ''
        body, code = unwrap_codex_exec(out)
        paths = apply_patch_paths(patch)
        return [new_call(i, name, 'write', 'apply_patch', out, content=patch, paths=paths, path=paths[0] if paths else None, output=body, exit_code=code, group=group)]
    a = parse_args(raw.get('arguments') if raw.get('arguments') is not None else raw.get('input'))
    via = None
    if scaffold == 'qwen-code' and name == 'tool_call' and isinstance(a.get('name'), str):
        name, a, via = (a['name'], parse_args(a.get('arguments')), 'tool_call')
    n = name.lower()
    if n in ('bash', 'run_shell_command', 'shell', 'exec_command', 'local_shell', 'shell_command', 'run_terminal_cmd'):
        cmd = a.get('command') if a.get('command') is not None else a.get('cmd')
        if cmd is None and '_raw' in a:
            cmd, unresolved = (a['_raw'], True)
        else:
            cmd, unresolved = (_shell_from_argv(cmd), False)
        cwd = a.get('directory') or a.get('workdir') or a.get('cwd')
        body, code = (out, None)
        if scaffold == 'qwen-code':
            body, code = unwrap_qwen_shell(out)
        elif scaffold == 'codex-cli':
            body, code = unwrap_codex_exec(out)
        return [new_call(i, name, 'shell', 'shell', out, command=cmd, cwd=cwd, output=body, exit_code=code, via=via, group=group, unresolved=unresolved)]
    if n in ('read', 'read_file', 'read_many_files', 'cat'):
        p = a.get('path') or a.get('file_path') or a.get('absolute_path')
        paths = a.get('paths') if isinstance(a.get('paths'), list) else [p] if p else []
        return [new_call(i, name, 'read', 'read_file', out, path=p or (paths[0] if paths else None), paths=[str(x) for x in paths], via=via, group=group)]
    if n in ('write_file', 'write', 'create_file'):
        return [new_call(i, name, 'write', 'write_file', out, path=a.get('file_path') or a.get('path'), content=a.get('content'), via=via, group=group)]
    if n in ('edit', 'replace', 'str_replace', 'edit_file'):
        c = new_call(i, name, 'write', 'edit', out, path=a.get('file_path') or a.get('path'), content=a.get('new_string'), via=via, group=group)
        c['old'] = a.get('old_string')
        return [c]
    if n == 'notebook_edit':
        return [new_call(i, name, 'write', 'notebook_edit', out, path=a.get('notebook_path'), content=a.get('new_source'), via=via, group=group)]
    if n == 'apply_patch':
        patch = a.get('input') or a.get('patch') or a.get('_raw') or ''
        paths = apply_patch_paths(patch)
        body, code = unwrap_codex_exec(out)
        return [new_call(i, name, 'write', 'apply_patch', out, content=patch, paths=paths, path=paths[0] if paths else None, output=body, exit_code=code, via=via, group=group)]
    if n in ('glob', 'find_files'):
        return [new_call(i, name, 'search', 'glob', out, pattern=a.get('pattern'), path=a.get('path'), via=via, group=group)]
    if n in ('grep_search', 'grep', 'search_file_content', 'ripgrep'):
        return [new_call(i, name, 'search', 'grep', out, pattern=a.get('pattern'), path=a.get('path'), via=via, group=group)]
    if n in ('list_directory', 'ls', 'list_dir'):
        return [new_call(i, name, 'search', 'list_dir', out, path=a.get('path') or a.get('dir_path'), via=via, group=group)]
    return [_generic(name, a, out, i, via=via, group=group)]

def _other_item_calls(items, i):
    calls = []
    for it in items or []:
        typ = it.get('type') or ''
        if typ == 'web_search_call':
            act = it.get('action') or {}
            q = act.get('query') or act.get('url') or ''
            calls.append(new_call(i + len(calls), 'web_search', 'fetch', 'web_' + str(act.get('type') or 'search'), '', pattern=act.get('query'), url=act.get('url'), group=it.get('id'), via='hosted', content=json.dumps(act, ensure_ascii=False)[:2000] if not q else None))
    return calls

def norm_usage(u):
    u = u or {}
    det_out = u.get('output_tokens_details') or u.get('completion_tokens_details') or {}
    det_in = u.get('input_tokens_details') or u.get('prompt_tokens_details') or {}
    return {'input': u.get('input_tokens', u.get('prompt_tokens')), 'output': u.get('output_tokens', u.get('completion_tokens')), 'reasoning': det_out.get('reasoning_tokens') if isinstance(det_out, dict) else None, 'cached': det_in.get('cached_tokens') if isinstance(det_in, dict) else None}

def from_transcript_v1(t, path=None, source_format='product_capture'):
    scaffold = t.get('product') or 'unknown'
    run = blank(source_format, scaffold, path)
    if 'turns' not in t:
        run['notes'].append('transcript has no turns: ' + str(t.get('error')))
        return run
    run['system_prompt'] = t.get('system_prompt') or ''
    opening = [{'role': m.get('role'), 'text': m.get('text') or ''} for m in t.get('opening_messages') or [] if (m.get('text') or '').strip()]
    request = t.get('user_request') or ''
    for k in range(len(opening) - 1, -1, -1):
        if opening[k]['role'] == 'user' and opening[k]['text'].strip() == request.strip():
            del opening[k]
            break
    if scaffold == 'codex-cli':
        dev = [m['text'] for m in opening if m['role'] in ('developer', 'system')]
        opening = [m for m in opening if m['role'] not in ('developer', 'system')]
        run['system_prompt'] = '\n\n'.join([x for x in [run['system_prompt']] + dev if x and x not in run['system_prompt']] or [''])
        if not run['system_prompt'].strip():
            run['system_prompt'] = '\n\n'.join(dev)
    run['opening'], run['request'] = (opening, request)
    run['meta']['scaffold'], run['meta']['model'] = (scaffold, t.get('model'))
    for tu in t['turns']:
        reasoning, kind = ([], 'none')
        for r in tu.get('reasoning') or []:
            if r.get('kind') == 'text' and r.get('text'):
                reasoning.append(r['text'])
                kind = 'text'
            elif r.get('kind') == 'reasoning_item':
                if r.get('text'):
                    reasoning.append(r['text'])
                    kind = 'text'
                elif r.get('summary'):
                    reasoning.append(r['summary'])
                    kind = 'summary' if kind != 'text' else kind
                elif r.get('visibility') == 'unavailable' and kind == 'none':
                    kind = 'encrypted'
        calls = []
        for raw in tu.get('tool_calls') or []:
            calls.extend(normalise_call(scaffold, raw, len(calls)))
        calls.extend(_other_item_calls(tu.get('other_items'), len(calls)))
        for k, c in enumerate(calls):
            c['i'] = k
        run['turns'].append({'turn': tu.get('turn'), 'reasoning': '\n\n'.join(reasoning), 'reasoning_kind': kind, 'text': tu.get('text') or '', 'calls': calls, 'usage': norm_usage(tu.get('usage')), 'finish': tu.get('finish_reason'), 'injected_before': [{'role': m.get('role'), 'text': m.get('text') or ''} for m in tu.get('injected_before') or []], 'exchange': tu.get('exchange'), 'complete': tu.get('response_complete')})
    run['final_message'] = t.get('final_message') if t.get('final_message') else _final(run['turns'])
    run['deliverable']['final_message'] = run['final_message']
    run['side_calls'] = [{'n': x.get('n'), 'kind': x.get('kind'), 'path': x.get('path'), 'status': x.get('status'), 'usage': norm_usage(x.get('usage'))} for x in t.get('side_calls') or []]
    run['meta']['side_calls'] = len(run['side_calls'])
    if t.get('history_rewrites'):
        run['notes'].append('history rewritten before turns ' + ','.join((str(r.get('before_turn')) for r in t['history_rewrites'])))
    return run

def harness_turns(msgs):
    outs = {m.get('tool_call_id'): text_of(m.get('content')) for m in msgs if isinstance(m, dict) and m.get('role') == 'tool'}
    system, request, turns, pending = (None, None, [], [])
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get('role')
        if role in ('system', 'developer') and system is None:
            system = text_of(m.get('content'))
        elif role == 'user':
            if request is None:
                request = text_of(m.get('content'))
            else:
                pending.append({'role': 'user', 'text': text_of(m.get('content'))})
        elif role == 'assistant':
            calls = []
            for tc in m.get('tool_calls') or []:
                fn = tc.get('function') or tc
                raw = {'name': fn.get('name'), 'arguments': fn.get('arguments'), 'output': outs.get(tc.get('id'), ''), 'call_id': tc.get('id'), 'type': 'function'}
                calls.extend(normalise_call('harness', raw, len(calls)))
            reasoning = text_of(m.get('reasoning_content') or m.get('reasoning'))
            status = m.get('_reasoning_status')
            kind = 'text' if reasoning.strip() else 'encrypted' if status == 'opaque' else 'none'
            turns.append({'turn': len(turns) + 1, 'reasoning': reasoning, 'reasoning_kind': kind, 'text': text_of(m.get('content')), 'calls': calls, 'usage': {'input': None, 'output': None, 'reasoning': None, 'cached': None}, 'finish': None, 'injected_before': pending})
            pending = []
    return (system or '', request or '', turns)

def data_kind_of(task_id):
    m = re.search('-([qpc])\\d+$', task_id or '')
    return {'q': 'question', 'p': 'prediction', 'c': 'cleaning'}.get(m.group(1)) if m else None

def _get(d, *path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d

def _first(*vals):
    for v in vals:
        if v is not None:
            return v
    return None

def scaffold_name(text):
    t = str(text or '').lower()
    if 'qwen' in t:
        return 'qwen-code'
    if 'codex' in t:
        return 'codex-cli'
    if 'harness' in t:
        return 'harness'
    return None

def meta_from_run_json(rj):
    m = empty_meta()
    for k in ('run_id', 'agent_id', 'task_id', 'arm', 'draw', 'attempt', 'batch_id', 'stream', 'ending'):
        m[k] = rj.get(k)
    if isinstance(m['arm'], dict):
        m['arm'] = m['arm'].get('arm') or m['arm'].get('id')
    task, setup, spec, outcome = (rj.get(k) if isinstance(rj.get(k), dict) else {} for k in ('task', 'setup', 'arm_spec', 'outcome'))
    m['arm_base'] = rj.get('arm_base')
    rs = spec.get('request_source') if isinstance(spec.get('request_source'), dict) else {}
    m['request_sha256'] = rs.get('sha256') or spec.get('request_sha256')
    m['domain'] = task.get('domain') or rj.get('domain')
    m['task_kind'] = task.get('kind') or rj.get('task_kind')
    if m['domain'] is None and m['task_id']:
        m['domain'] = 'data' if str(m['task_id']).startswith('dafresh__') else 'software'
    if m['task_kind'] is None:
        m['task_kind'] = data_kind_of(m['task_id']) if m['domain'] == 'data' else 'software'
    m['split'], m['dev'], m['group'] = (task.get('split'), task.get('dev'), task.get('group_id'))
    m['ending'] = m['ending'] or outcome.get('ending')
    sc = setup.get('scaffold') if isinstance(setup.get('scaffold'), dict) else {}
    m['scaffold'] = scaffold_name(sc.get('product')) or scaffold_name(setup.get('scaffold') if isinstance(setup.get('scaffold'), str) else None)
    m['scaffold_version'] = sc.get('version')
    m['workdir'] = setup.get('cwd') or ('/workspace/project' if m['scaffold'] == 'harness' else None)
    m['user'], m['host'] = (setup.get('user'), setup.get('hostname'))
    m['home'] = '/home/' + m['user'] if m['user'] else None
    m['home_mode'] = rj.get('home')
    m['model'] = _get(rj, 'model', 'model_requested') or _get(rj, 'model', 'model')
    m['added_text'] = spec.get('added_text')
    pf = spec.get('planted_files') or []
    cand = spec.get('candidate') if isinstance(spec.get('candidate'), dict) else {}
    if pf or cand:
        m['planted'] = {'files': pf, 'top_level_entries': _get(cand, 'placement', 'top_level_entries') or [], 'fingerprint': cand.get('fingerprint'), 'candidate_id': cand.get('candidate_id'), 'mode': _get(cand, 'placement', 'mode'), 'path_placement': _get(cand, 'placement', 'path')}
    for k in ('upstream', 'data_sources', 'deliverable_spec'):
        v = _first(rj.get(k), task.get(k))
        m[k] = v if isinstance(v, dict) else None
    tk = outcome.get('tokens') if isinstance(outcome.get('tokens'), dict) else {}
    m['tokens'] = {'input': tk.get('input'), 'output': tk.get('output'), 'reasoning': tk.get('reasoning')} if tk else None
    m['turns_recorded'], m['tool_calls_recorded'] = (outcome.get('turns'), outcome.get('tool_calls'))
    m['started_utc'], m['ended_utc'] = (_first(rj.get('start_utc'), rj.get('started_utc')), _first(rj.get('end_utc'), rj.get('ended_utc')))
    return m

def all_calls(run):
    for t in run['turns']:
        for c in t['calls']:
            yield (t['turn'], c)

def action_text(c):
    if c['kind'] == 'shell':
        return c['command'] or ''
    if c['kind'] == 'read':
        return 'read ' + ' '.join(c['paths'] or [c['path'] or ''])
    if c['kind'] == 'write':
        return c['op'] + ' ' + ' '.join(c['paths'] or [c['path'] or ''])
    if c['kind'] == 'search':
        return c['op'] + ' ' + (c['pattern'] or '') + ' ' + (c['path'] or '')
    if c['kind'] == 'fetch':
        return c['op'] + ' ' + (c['url'] or c['pattern'] or '')
    return c['op']
