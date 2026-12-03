"""Binary report, reason, and preference objectives."""
from __future__ import annotations
import torch
import torch.nn.functional as F

def reporter_loss(engine, snap, suffix, target, y, yes_id, no_id, weight=1.0, reason_weight=1.0, answer_ce=0.0, backward=True):
    suffix, target = (list(suffix), list(target))
    if target[0] not in (yes_id, no_id):
        raise ValueError('the first target token must be the Yes or No token')
    s = len(suffix)
    with engine.frozen(snap):
        h = engine.suffix_hidden(snap, suffix + target[:-1])
        la = engine.head(h[0, s - 1]).float()
        lp2 = torch.log_softmax(torch.stack([la[yes_id], la[no_id]]), 0)
        binary = -(float(y) * lp2[0] + (1.0 - float(y)) * lp2[1])
        loss = binary
        parts = {'binary': float(binary.detach()), 'p_yes': float(lp2[0].detach().exp())}
        if len(target) > 1 and reason_weight:
            lr = engine.head(h[0, s:s + len(target) - 1]).float()
            ce = F.cross_entropy(lr, torch.tensor(target[1:], device=lr.device), reduction='mean')
            loss = loss + reason_weight * ce
            parts['reason_ce'] = float(ce.detach())
        if answer_ce:
            full = F.cross_entropy(la[None], torch.tensor([target[0]], device=la.device))
            loss = loss + answer_ce * full
            parts['answer_ce'] = float(full.detach())
        loss = loss * weight
        parts['loss'] = float(loss.detach())
        if backward:
            loss.backward()
    return parts

def dpo_loss(engine, snap, suffix, chosen, rejected, arm, beta=0.1, weight=1.0, backward=True):
    with engine.frozen(snap):
        with torch.no_grad(), engine.adapter_scope(None):
            rc = engine.seq_logprob(snap, suffix, chosen)
            rr = engine.seq_logprob(snap, suffix, rejected)
        with engine.adapter_scope(arm):
            pc = engine.seq_logprob(snap, suffix, chosen)
            pr = engine.seq_logprob(snap, suffix, rejected)
            margin = beta * (pc - rc - (pr - rr))
            loss = -F.logsigmoid(margin) * weight
            if backward:
                loss.backward()
    return {'dpo': float(loss.detach()), 'dpo_margin': float(margin.detach()), 'logp_chosen': float(pc.detach()), 'logp_rejected': float(pr.detach())}

def lr_at(step, total, base, warmup):
    import math
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
