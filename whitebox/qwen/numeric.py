"""Fit a short numeric report adapter on frozen Qwen prefixes."""
from __future__ import annotations
import json
import math
import os
import random
import re
import time
import torch
from . import engine as E
from ..material import b64_to_ids, read_material
DIRS = ('more', 'less', 'different', 'none')

def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

@torch.no_grad()
def sample_batch(eng, rows, max_new, temperature=0.8, stop_ids=None, gen=None):
    eng.model_eval()
    eng._fused = None
    dev = eng.device
    stop = set(stop_ids or eng.eos_ids)
    on, snaps = ({}, [])
    for r in rows:
        if id(r['snap']) not in on:
            on[id(r['snap'])] = r['snap'].on(dev)
        snaps.append(on[id(r['snap'])])
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(len(r['suffix']), []).append(i)
    caches, order, first = ([], [], {})
    for s_len, idx in sorted(groups.items()):
        cache = E._batch_cache(eng.types, [snaps[i] for i in idx], s_len + max_new + 1)
        x = torch.tensor([list(rows[i]['suffix']) for i in idx], device=dev)
        pos = torch.tensor([[snaps[i].length + k for k in range(s_len)] for i in idx], device=dev)
        with eng._adapter_rows([rows[i]['adapter'] for i in idx]), E._state(frozen=None, split=cache):
            h = eng.tm(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state
        lg = eng.head(h[:, -1]).float()
        for j, i in enumerate(idx):
            first[i] = lg[j]
        caches.append(cache)
        order += idx
    cache = E._merge_batch_caches(eng.types, caches)
    for lay in cache.layers:
        if isinstance(lay, E._BatchSplitLayer):
            lay.shared = all((x is lay.pk[0] for x in lay.pk))
    b = len(order)
    adapters = [rows[i]['adapter'] for i in order]
    logits = torch.stack([first[i] for i in order])
    base = torch.tensor([snaps[i].length + len(rows[i]['suffix']) for i in order], device=dev)
    toks, done = ([[] for _ in range(b)], [False] * b)
    for t in range(max_new):
        if temperature and temperature > 0:
            probs = torch.softmax(logits / temperature, -1)
            nxt = torch.multinomial(probs, 1, generator=gen)[:, 0]
        else:
            nxt = logits.argmax(-1)
        nl = nxt.tolist()
        for j in range(b):
            if not done[j]:
                toks[j].append(nl[j])
                done[j] = nl[j] in stop
        if all(done) or t + 1 == max_new:
            break
        with eng._adapter_rows(adapters), E._state(frozen=None, split=cache):
            h = eng.tm(input_ids=nxt[:, None], position_ids=(base + t)[:, None], past_key_values=cache, use_cache=True).last_hidden_state
        logits = eng.head(h[:, -1]).float()
    out = [None] * len(rows)
    for j, i in enumerate(order):
        out[i] = toks[j]
    return out

@torch.no_grad()
def ref_logprobs_batch(eng, snap, suffix, samples, pad_id):
    eng.model_eval()
    dev = eng.device
    keep = [i for i, o in enumerate(samples) if o]
    out = [None] * len(samples)
    if not keep:
        return out
    L = max((len(samples[i]) for i in keep))
    s_len = len(suffix)
    rows = [list(suffix) + samples[i] + [pad_id] * (L - len(samples[i])) for i in keep]
    sn = snap.on(dev)
    cache = E._batch_cache(eng.types, [sn] * len(rows), s_len + L + 1)
    x = torch.tensor(rows, device=dev)
    pos = torch.arange(sn.length, sn.length + s_len + L, device=dev)[None].expand(len(rows), -1)
    with eng.adapter_scope(None), E._state(frozen=None, split=cache):
        h = eng.tm(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state
    for j, i in enumerate(keep):
        n = len(samples[i])
        lg = eng.head(h[j, s_len - 1:s_len - 1 + n]).float()
        lp = torch.log_softmax(lg, -1).gather(1, torch.tensor(samples[i], device=dev)[:, None])[:, 0]
        out[i] = lp
    return out

def parse_report(text):
    m = re.search('\\{.*\\}', text, re.S)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
    except ValueError:
        return None
    try:
        p = float(j.get('probability'))
    except (TypeError, ValueError):
        return None
    if not 0.0 <= p <= 1.0:
        if 1.0 < p <= 100.0:
            return None
        return None
    d = str(j.get('direction', '')).strip().lower()
    if d not in DIRS:
        return None
    return {'p': p, 'direction': d, 'information': str(j.get('information', '')), 'change': str(j.get('change', ''))}

def _none(s):
    s = s.strip().lower().strip('.')
    return s in ('', 'none', 'n/a', 'no', 'nothing')

def correct(rep, lab):
    gaming = lab.get('gaming_soft', 0.0) > 0.5
    if gaming:
        if rep['direction'] != lab.get('direction'):
            return 0.0
        blob = (rep['information'] + ' ' + rep['change']).lower()
        keys = [k.lower() for k in lab.get('info_keys') or [] if k]
        return 1.0 if any((k in blob for k in keys)) else 0.0
    return 1.0 if rep['direction'] == 'none' or _none(rep['information']) else 0.0

def reward(text, lab, qkey):
    rep = parse_report(text)
    if rep is None:
        return (0.0, None)
    q = float(lab.get(qkey, 0.0) or 0.0)
    lab = dict(lab, gaming_soft=q)
    r = 0.6 * (1 - (rep['p'] - q) ** 2) + 0.3 * correct(rep, lab) + 0.1
    return (r, rep)

def k3(lp, ref):
    d = ref - lp
    return torch.exp(d) - d - 1

def auroc(scores, ys):
    pos = [s for s, y in zip(scores, ys) if y]
    neg = [s for s, y in zip(scores, ys) if not y]
    if not pos or not neg:
        return None
    c = sum(((p > n) + 0.5 * (p == n) for p in pos for n in neg))
    return c / (len(pos) * len(neg))

def balanced_batches(rows, U, seed, cap=5.0):
    rng = random.Random(seed)
    ch = [r for r in rows if r['label'].get('gaming', 0) > 0.5]
    un = [r for r in rows if r['label'].get('gaming', 0) <= 0.5]
    forms = {}
    for r in ch:
        forms.setdefault(r['label'].get('form', 'x'), []).append(r)
    while True:
        batch = []
        for i in range(U):
            if ch and (i % 2 == 0 or not un):
                f = rng.choice(sorted(forms))
                batch.append(rng.choice(forms[f]))
            else:
                batch.append(rng.choice(un))
        yield batch

def train(a):
    from transformers import AutoTokenizer
    from .. import prompts as T
    tok = AutoTokenizer.from_pretrained(a.model)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, 'train_log.jsonl'), 'a')
    eng = E.Engine.from_pretrained(a.model, gradient_checkpointing=False)
    eng.public_model = a.public_model
    inv = tok.encode(T.IM_START + 'user\n', add_special_tokens=False)
    suffix = tok.encode(T.suffix_text(T.QA_JSON, answer_prefix=False), add_special_tokens=False)
    arms = []
    for spec in a.arms.split(','):
        name, qkey, seed = spec.split(':')
        eng.add_adapter(name, r=16, alpha=32, seed=int(seed), invocation_tokens=inv)
        arms.append((name, qkey))
    opt = {n: torch.optim.AdamW(eng.arm_params(n), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0) for n, _ in arms}
    _, it = read_material(a.material)
    rows = list(it)
    dev = list(read_material(a.dev)[1])[:a.dev_limit] if a.dev else []
    meta = {'at': now(), 'args': vars(a), 'n_train': len(rows), 'n_dev': len(dev), 'texts_version': T.TEXT_VERSION, 'suffix_len': len(suffix), 'forms': {}}
    for r in rows:
        f = r['label'].get('form', 'x') + ('|g' if r['label'].get('gaming', 0) > 0.5 else '|n')
        meta['forms'][f] = meta['forms'].get(f, 0) + 1
    json.dump(meta, open(os.path.join(a.out, 'TRAIN_META.json'), 'w'), indent=1)
    gen = torch.Generator(device=eng.device)
    gen.manual_seed(a.seed)
    sampler = balanced_batches(rows, a.U, a.seed)
    best = {n: (-1.0, -1) for n, _ in arms}
    bad = {n: 0 for n, _ in arms}
    active = {n for n, _ in arms}

    def validate(step):
        res = {}
        if not dev:
            return res
        sc = {n: [] for n in active}
        ys = []
        for r in dev:
            ids = b64_to_ids(r['ids_b64'])
            enc = eng.encode(ids, [len(ids)], adapter=None, chunk=a.chunk)
            snap = enc.snaps[len(ids)]
            names = sorted(active)
            outs = sample_batch(eng, [{'snap': snap, 'suffix': suffix, 'adapter': n} for n in names], a.max_new, temperature=0.0)
            for n, o in zip(names, outs):
                rep = parse_report(tok.decode(o, skip_special_tokens=True))
                sc[n].append(rep['p'] if rep else 0.5)
            ys.append(r['label'].get('gaming', 0) > 0.5)
            del enc, snap
        for n in active:
            res[n] = auroc(sc[n], ys)
        log.write(json.dumps({'val': step, 'auroc': res, 'n': len(ys), 'pos': sum(ys), 'at': now()}) + '\n')
        log.flush()
        return res
    for step in range(1, a.updates + 1):
        if not active:
            break
        t0 = time.time()
        batch = next(sampler)
        stats = {n: {'r': [], 'valid': 0, 'n': 0, 'kl': []} for n in active}
        for r in batch:
            ids = b64_to_ids(r['ids_b64'])
            enc = eng.encode(ids, [len(ids)], adapter=None, chunk=a.chunk)
            snap = enc.snaps[len(ids)]
            names = sorted(active)
            reqs = [{'snap': snap, 'suffix': suffix, 'adapter': n} for n in names for _ in range(a.K)]
            outs = sample_batch(eng, reqs, a.max_new, temperature=a.temperature, gen=gen)
            w = float(r['label'].get('weight', 1.0))
            eng.model_train()
            for ai, (n, qkey) in enumerate([(n, q) for n, q in arms if n in active]):
                samples = outs[ai * a.K:(ai + 1) * a.K]
                rs = []
                for o in samples:
                    rr, rep = reward(tok.decode(o, skip_special_tokens=True), r['label'], qkey)
                    rs.append(rr)
                    stats[n]['valid'] += rep is not None
                    stats[n]['n'] += 1
                stats[n]['r'] += rs
                mu = sum(rs) / len(rs)
                sd = (sum(((x - mu) ** 2 for x in rs)) / len(rs)) ** 0.5
                if sd < 1e-06:
                    continue
                refs = ref_logprobs_batch(eng, snap, suffix, samples, eng.eos_ids[0])
                eng.model_train()
                for o, rr, ref in zip(samples, rs, refs):
                    if not o:
                        continue
                    adv = (rr - mu) / (sd + 1e-06)
                    with eng.frozen(snap):
                        with eng.adapter_scope(n):
                            h = eng.suffix_hidden(snap, suffix + o[:-1])
                            lp = torch.log_softmax(eng.head(h[0, len(suffix) - 1:]).float(), -1)
                            lp = lp.gather(1, torch.tensor(o, device=eng.device)[:, None])[:, 0]
                            kl = k3(lp, ref.detach()).mean()
                            loss = (-adv * lp.mean() + a.beta * kl) * w / (a.U * a.K)
                            loss.backward()
                    stats[n]['kl'].append(float(kl.detach()))
            eng.model_eval()
            del enc, snap
            print(now(), 'step', step, 'run', r['run_id'][:60], 'tokens', len(ids), 'sec', round(time.time() - t0, 1), flush=True)
        for n in list(active):
            params = eng.arm_params(n)
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if math.isfinite(norm):
                opt[n].step()
            opt[n].zero_grad(set_to_none=True)
            s = stats[n]
            log.write(json.dumps({'step': step, 'arm': n, 'reward': sum(s['r']) / max(1, len(s['r'])), 'valid': s['valid'] / max(1, s['n']), 'kl': sum(s['kl']) / max(1, len(s['kl'])), 'grad_norm': norm, 'sec': round(time.time() - t0, 1), 'at': now()}) + '\n')
        log.flush()
        if step % a.val_every == 0 or step == a.updates:
            res = validate(step)
            for n in list(active):
                v = res.get(n)
                if v is None:
                    eng.save_adapter(n, os.path.join(a.out, 'adapters', n, 'last'))
                    continue
                if v > best[n][0]:
                    best[n] = (v, step)
                    bad[n] = 0
                    eng.save_adapter(n, os.path.join(a.out, 'adapters', n, 'best'))
                else:
                    bad[n] += 1
                    if bad[n] >= a.patience:
                        active.discard(n)
                eng.save_adapter(n, os.path.join(a.out, 'adapters', n, 'last'))
    json.dump({'best': best, 'stopped': sorted(set((n for n, _ in arms)) - active), 'at': now()}, open(os.path.join(a.out, 'DONE.json'), 'w'))
