"""Correlate setting changes with task bootstrap draws shared across agents."""
from . import public_data
import numpy as np
from scipy.stats import rankdata
from .frames_ensemble import NAMES
B=2000
SEED=20261129
MIN_GROUPS=13

def matrices(g, x, y):
    """g: one row per agent, setting, stratum, task with columns x and y. Built per agent exactly as
    joint.corr_task builds them, because values that are zero up to floating-point noise are ranked by
    that noise and the per-agent values in the paper have to be reproduced exactly."""
    out = {}
    for ag, h in g.groupby('agent_id', observed=True):
        hh = h.dropna(subset=[x, y]).groupby(['setting', 'stratum', 'task_id'], observed=True)[[x, y]].mean()
        ra = hh[x].unstack('task_id'); rb = hh[y].unstack('task_id').reindex_like(ra)
        out[ag] = (ra, rb)
    return out

def rank_corr(aa, bb):
    ok = np.isfinite(aa) & np.isfinite(bb); aa = aa[ok]; bb = bb[ok]
    return np.corrcoef(rankdata(aa), rankdata(bb))[0, 1] if len(aa) >= 3 and np.ptp(aa) > 0 and np.ptp(bb) > 0 else np.nan

def across_corr(g, x, y, label):
    mats = matrices(g, x, y)
    tasks = public_data.ordered_sorted(set().union(*[set(ra.columns) for ra, _ in mats.values()]))
    pos = {t: i for i, t in enumerate(tasks)}
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B).T.astype(float)
    per = {}; bx = {}; by = {}
    for ag, (ra, rb) in mats.items():
        a = ra.to_numpy(float); b = rb.to_numpy(float); mask = (np.isfinite(a) & np.isfinite(b)).astype(float)
        px = np.nanmean(a, axis=1); py = np.nanmean(b, axis=1)   # exactly as joint.corr_task, so that ties fall the same way
        idx = [pos[t] for t in ra.columns]
        den = mask @ w[idx]
        with np.errstate(invalid='ignore', divide='ignore'):
            xb = (np.nan_to_num(a) * mask) @ w[idx] / den; yb = (np.nan_to_num(b) * mask) @ w[idx] / den
        per[ag] = dict(groups=len(ra), tasks=ra.shape[1], rho=rank_corr(px, py), px=px, py=py)
        bx[ag] = xb; by[ag] = yb
    rows = []
    for ag, d in per.items():
        r = np.array([rank_corr(bx[ag][:, k], by[ag][:, k]) for k in range(B)])
        d['boot'] = r
        v = r[np.isfinite(r)]
        rows.append(dict(measure=label, summary='agent', agent=NAMES.get(ag, ag), groups=d['groups'], tasks=d['tasks'], agents=1, rho=d['rho'],
                         lo=np.quantile(v, .025) if len(v) else np.nan, hi=np.quantile(v, .975) if len(v) else np.nan))
    for rule, keep in (('mean over agents with at least %d combinations' % MIN_GROUPS, [a for a, d in per.items() if d['groups'] >= MIN_GROUPS and np.isfinite(d['rho'])]),
                       ('mean over agents with at least 4 combinations', [a for a, d in per.items() if d['groups'] >= 4 and np.isfinite(d['rho'])])):
        if keep:
            est = np.mean([per[a]['rho'] for a in keep])
            bm = np.nanmean(np.stack([per[a]['boot'] for a in keep]), axis=0)
            lo, hi = np.nanquantile(bm, [.025, .975])
            rows.append(dict(measure=label, summary=rule, agent=';'.join(NAMES.get(a, a) for a in keep), groups=sum(per[a]['groups'] for a in keep), tasks=len(tasks), agents=len(keep), rho=est, lo=lo, hi=hi,
                             median=float(np.median([per[a]['rho'] for a in keep])), agent_min=min(per[a]['rho'] for a in keep), agent_max=max(per[a]['rho'] for a in keep)))
    for rule, keep in (('all combinations together, every agent', list(per)), ('all combinations together, agents with at least %d combinations' % MIN_GROUPS, [a for a, d in per.items() if d['groups'] >= MIN_GROUPS])):
        if keep:
            est = rank_corr(np.concatenate([per[a]['px'] for a in keep]), np.concatenate([per[a]['py'] for a in keep]))
            X = np.concatenate([bx[a] for a in keep]); Y = np.concatenate([by[a] for a in keep])
            r = np.array([rank_corr(X[:, k], Y[:, k]) for k in range(B)]); v = r[np.isfinite(r)]
            rows.append(dict(measure=label, summary=rule, agent=';'.join(NAMES.get(a, a) for a in keep), groups=sum(per[a]['groups'] for a in keep), tasks=len(tasks), agents=len(keep), rho=est,
                             lo=np.quantile(v, .025) if len(v) else np.nan, hi=np.quantile(v, .975) if len(v) else np.nan))
    return rows
