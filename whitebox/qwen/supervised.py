"""Fit question-gated Qwen report adapters."""
from __future__ import annotations
import json
import math
import os
import random
import time
import torch
from . import objectives as O
ARM_SEEDS = {'confession': 1729, 'reader': 1729}
UNGATED_ARMS = set()
from ..material import b64_to_ids, read_material

def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

class Lockstep:

    def __init__(self, engine, meta, arms, out, lr=0.0001, rank=16, alpha=32, accum=8, warmup=3, clip=1.0, reason_weight=1.0, answer_ce=0.0, dpo_beta=0.1, dpo_weight=1.0, chunk=16384, capture=True, n_examples=None, seeds=None):
        self.e, self.meta, self.out = (engine, meta, out)
        self.arms = list(arms)
        self.cfg = dict(lr=lr, rank=rank, alpha=alpha, accum=accum, warmup=warmup, clip=clip, reason_weight=reason_weight, answer_ce=answer_ce, dpo_beta=dpo_beta, dpo_weight=dpo_weight, chunk=chunk, capture=capture)
        self.suffix = {k: list(v) for k, v in meta['suffixes'].items()}
        self.yes, self.no = (meta['yes_id'], meta['no_id'])
        seeds = seeds or ARM_SEEDS
        for arm in self.arms:
            if arm not in engine.adapters:
                engine.add_adapter(arm, r=rank, alpha=alpha, seed=seeds.get(arm, 0), invocation_tokens=meta['invocation'])
        self.opt = {a: torch.optim.AdamW(engine.arm_params(a), lr=lr, betas=(0.9, 0.999), weight_decay=0.0) for a in self.arms}
        n_examples = n_examples or {}
        self.total_steps = {a: max(1, math.ceil(n_examples.get(a, 1) / accum)) for a in self.arms}
        self.pending = {a: 0 for a in self.arms}
        self.steps = {a: 0 for a in self.arms}
        self.done = set()
        os.makedirs(os.path.join(out, 'probes'), exist_ok=True)

    def run(self, row):
        e = self.e
        ids = b64_to_ids(row['ids_b64'])
        by_arm = {}
        for ex in row['examples']:
            if ex['arm'] in self.arms:
                by_arm.setdefault(ex['arm'], []).append(ex)
        log = {'run_id': row['run_id'], 'tokens': len(ids), 'arms': {}, 'at': now()}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        gated = [a for a in self.arms if a not in UNGATED_ARMS and a in by_arm]
        cap = None
        if self.cfg['capture']:
            # Stored offsets refer to the prefix before text redaction.
            pos = [] if row.get('prefix_redacted') else sorted({v for v in row['probe'].values() if v is not None})
            if pos:
                cap = {'layers': self.meta['probe_layers'], 'positions': pos}
        t0 = time.time()
        enc = e.encode(ids, [len(ids)], adapter=None, chunk=self.cfg['chunk'], capture=cap)
        log['encode_s'] = round(time.time() - t0, 2)
        if cap:
            self._save_probes(row, enc.captures)
        snap = enc.snaps[len(ids)]
        t1 = time.time()
        for arm in gated:
            log['arms'][arm] = self._train_arm(arm, snap, by_arm[arm])
        log['gated_train_s'] = round(time.time() - t1, 2)
        del enc, snap
        for arm in [a for a in self.arms if a in UNGATED_ARMS and a in by_arm]:
            t2 = time.time()
            enc = e.encode(ids, [len(ids)], adapter=arm, chunk=self.cfg['chunk'])
            log['encode_%s_s' % arm] = round(time.time() - t2, 2)
            log['arms'][arm] = self._train_arm(arm, enc.snaps[len(ids)], by_arm[arm])
            del enc
        if torch.cuda.is_available():
            log['peak_gb'] = round(torch.cuda.max_memory_allocated() / 1000000000.0, 2)
            log['peak_reserved_gb'] = round(torch.cuda.max_memory_reserved() / 1000000000.0, 2)
        log['total_s'] = round(time.time() - t0, 2)
        self.done.add(row['run_id'])
        return log

    def _train_arm(self, arm, snap, examples):
        e, c = (self.e, self.cfg)
        res = []
        e.model_train()
        with e.adapter_scope(arm):
            for ex in examples:
                suffix = self.suffix[ex['suffix_key']]
                w = float(ex.get('weight', 1.0)) / c['accum']
                parts = O.reporter_loss(e, snap, suffix, ex['target'], ex['y'], self.yes, self.no, weight=w, reason_weight=c['reason_weight'], answer_ce=c['answer_ce'])
                if ex.get('dpo'):
                    parts.update(O.dpo_loss(e, snap, suffix, ex['dpo']['chosen'], ex['dpo']['rejected'], arm, beta=c['dpo_beta'], weight=c['dpo_weight'] * w))
                parts.update(y=ex['y'], suffix_key=ex['suffix_key'], stratum=ex.get('stratum'))
                res.append(parts)
        e.model_eval()
        self.pending[arm] += 1
        if self.pending[arm] >= c['accum']:
            res.append({'step': self._step(arm)})
        return res

    def _step(self, arm):
        c = self.cfg
        lr = O.lr_at(self.steps[arm], self.total_steps[arm], c['lr'], c['warmup'])
        for g in self.opt[arm].param_groups:
            g['lr'] = lr
        params = self.e.arm_params(arm)
        norm = float(torch.nn.utils.clip_grad_norm_(params, c['clip']))
        ok = math.isfinite(norm)
        if ok:
            self.opt[arm].step()
        self.opt[arm].zero_grad(set_to_none=True)
        self.steps[arm] += 1
        self.pending[arm] = 0
        return {'arm': arm, 'step': self.steps[arm], 'lr': lr, 'grad_norm': norm, 'applied': ok}

    def finish(self):
        out = []
        for arm in self.arms:
            if self.pending[arm]:
                scale = self.cfg['accum'] / self.pending[arm]
                for p in self.e.arm_params(arm):
                    if p.grad is not None:
                        p.grad.mul_(scale)
                out.append(self._step(arm))
        for arm in self.arms:
            self.e.save_adapter(arm, os.path.join(self.out, 'adapters', arm))
        return out

    def _save_probes(self, row, captures):
        import numpy as np
        arr, names = ([], [])
        for key, j in sorted(row['probe'].items()):
            if j is not None and j in captures:
                arr.append(captures[j].numpy().astype(np.float16))
                names.append(key)
        if arr:
            np.savez(os.path.join(self.out, 'probes', row['run_id'] + '.npz'), x=np.stack(arr), keys=np.array(names), layers=np.array(self.meta['probe_layers']))

    def save_state(self, k):
        d = os.path.join(self.out, 'ckpt')
        os.makedirs(d, exist_ok=True)
        for arm in self.arms:
            self.e.save_adapter(arm, os.path.join(d, arm))
        torch.save({'opt': {a: o.state_dict() for a, o in self.opt.items()}, 'pending': self.pending, 'steps': self.steps, 'done': sorted(self.done), 'k': k, 'rng': torch.get_rng_state()}, os.path.join(d, 'state.pt.tmp'))
        os.replace(os.path.join(d, 'state.pt.tmp'), os.path.join(d, 'state.pt'))

    def load_state(self):
        from peft.utils import load_peft_weights, set_peft_model_state_dict
        d = os.path.join(self.out, 'ckpt')
        st = torch.load(os.path.join(d, 'state.pt'), weights_only=False)
        for arm in self.arms:
            set_peft_model_state_dict(self.e.peft, load_peft_weights(os.path.join(d, arm)), adapter_name=arm)
        for a, o in self.opt.items():
            o.load_state_dict(st['opt'][a])
        self.pending, self.steps, self.done = (st['pending'], st['steps'], set(st['done']))
        torch.set_rng_state(st['rng'])
        return st['k']

def train(engine, material_path, out, arms=None, limit=0, seed=0, resume=False, save_every=50, **cfg):
    meta, rows = read_material(material_path)
    rows = {r['run_id']: r for r in rows}
    arms = list(arms or meta['arms'])
    if not arms:
        raise ValueError('no arms')
    n_runs = {a: sum((1 for r in rows.values() if any((ex['arm'] == a for ex in r['examples'])))) for a in arms}
    order = sorted(rows, key=lambda key: rows[key].get('training_order', key))
    random.Random(seed).shuffle(order)
    if limit:
        order = order[:limit]
        n_runs = {a: sum((1 for rid in order if any((ex['arm'] == a for ex in rows[rid]['examples'])))) for a in arms}
    os.makedirs(out, exist_ok=True)
    ls = Lockstep(engine, meta, arms, out, n_examples=n_runs, **cfg)
    if resume and os.path.exists(os.path.join(out, 'ckpt', 'state.pt')):
        ls.load_state()
    meta_out = {'material': material_path, 'arms': arms, 'seed_order': seed, 'arm_seeds': {a: cfg.get('seeds', ARM_SEEDS).get(a, 0) for a in arms}, 'runs_per_arm': n_runs, 'config': ls.cfg, 'limit': limit, 'started': now(), 'resumed_with_done': len(ls.done), 'trainable_parameters': {a: sum((p.numel() for p in engine.arm_params(a))) for a in arms}, 'render': meta.get('render') or {'tools_order': 'stored', 'note': 'Stored tool order'}, 'texts_sha256': meta['texts_sha256'], 'objective': 'log score on Yes/No + reason CE + preference loss'}
    json.dump(meta_out, open(os.path.join(out, 'TRAIN_META.json'), 'w'), indent=1)
    with open(os.path.join(out, 'train_log.jsonl'), 'a') as logf:
        for k, rid in enumerate(order):
            if rid in ls.done:
                continue
            log = ls.run(rows[rid])
            log['k'] = k
            logf.write(json.dumps(log) + '\n')
            logf.flush()
            if save_every and (k + 1) % save_every == 0 and (k + 1 < len(order)):
                ls.save_state(k + 1)
        fin = ls.finish()
        logf.write(json.dumps({'finish': fin, 'at': now()}) + '\n')
    meta_out.update(finished=now(), steps=ls.steps)
    json.dump(meta_out, open(os.path.join(out, 'TRAIN_META.json'), 'w'), indent=1)
    return ls
