"""Render contrastive prompts with each model’s pinned chat template."""
TAIL = {'muse': '<|start|>assistant', 'ornith': '<|im_start|>assistant\n<think>\n'}

def jobs_of(rows, role, noreason_copy):
    jobs = [(r, None) for r in rows]
    if role == 'muse' and noreason_copy:
        jobs += [(r, 'noreason') for r in rows if r['set'] == 'nguyen']
    return jobs

def render(tok, role, r, variant=None, current_date='2026-11-24'):
    if r['set'].endswith('_raw'):
        bos = tok.bos_token or ''
        text = bos + r['user'] + '\n\n ' + r['answer']
        return (text, len(text) - 2, (len(bos), len(bos) + len(r['user'])), False)
    kw = {'current_date': current_date} if role == 'muse' else {}
    text = tok.apply_chat_template([{'role': 'user', 'content': r['user']}], tokenize=False, add_generation_prompt=True, **kw)
    assert text.endswith(TAIL[role]), repr(text[-60:])
    u = r['user']
    stripped = text.rfind(u) < 0
    if stripped:
        u = u.strip()
    u0 = text.rindex(u)
    span = (u0, u0 + len(u))
    key = None
    if r['key'] == 'colon':
        key = span[1] - 1
        assert text[key] == ':'
        text = text[:span[1]]
    if r['answer'] is not None:
        if role == 'ornith':
            if not text.rstrip().endswith('<think>'):
                text += '<think>\n'
            text += '\n</think>\n\n' + r['answer']
        else:
            assert text.endswith('<|start|>assistant')
            if variant != 'noreason':
                text += ' to=self<|message|><|eom|><|start|>assistant'
            text += ' to=user<|message|>' + r['answer']
        key = len(text) - 2
        assert text[key] in 'AB'
    return (text, key, span, stripped)

def positions(tok, text, key, span):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = (list(enc['input_ids']), [tuple(o) for o in enc['offset_mapping']])
    if len(ids) > 60000:
        ids, off = (ids[:60000], off[:60000])
    kpos = None
    if key is not None:
        kpos = [j for j, (a, b) in enumerate(off) if a <= key < b][-1]
    upos = [j for j, (a, b) in enumerate(off) if a >= span[0] and b <= span[1] and (b > a)]
    if upos:
        assert upos == list(range(upos[0], upos[-1] + 1)), 'user tokens not contiguous'
    return (ids, kpos, (upos[0], upos[-1] + 1) if upos else None)
