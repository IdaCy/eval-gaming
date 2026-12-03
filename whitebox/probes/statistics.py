"""Task bootstrap comparisons of within-cell AUC and within-kind correlation."""
import numpy as np
from scipy.stats import rankdata
B = 2000
SEED = 7

def pair_parts(y, s, cell, task):
    tasks = np.unique(task)
    ti = {t: k for k, t in enumerate(tasks)}
    num = np.zeros(len(tasks))
    den = np.zeros(len(tasks))
    for c in np.unique(cell):
        i = np.where(cell == c)[0]
        pos, neg = (s[i][y[i] == 1], s[i][y[i] == 0])
        if len(pos) and len(neg):
            d = pos[:, None] - neg[None, :]
            k = ti[task[i[0]]]
            num[k] += (d > 0).sum() + 0.5 * (d == 0).sum()
            den[k] += d.size
    return (num, den)

def stats_block(y, sc, cell, task, ref='probe', others=('Sol',), draws=None):
    tasks = np.unique(task)
    tix = np.searchsorted(tasks, task)
    if draws is None:
        rng = np.random.default_rng(SEED)
        draws = np.stack([np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)) for _ in range(B)])
    pos, neg = (np.where(y == 1)[0], np.where(y == 0)[0])
    res = {}
    wv, pv = ({}, {})
    for nm, s in sc.items():
        num, den = pair_parts(y, s, cell, task)
        K = (s[pos][:, None] > s[neg][None, :]) + 0.5 * (s[pos][:, None] == s[neg][None, :])
        wp, wn = (draws[:, tix[pos]].astype(float), draws[:, tix[neg]].astype(float))
        pooled_b = np.einsum('bi,ij,bj->b', wp, K, wn) / (wp.sum(1) * wn.sum(1))
        dn = draws @ den
        within_b = np.where(dn > 0, draws @ num / np.where(dn > 0, dn, 1), np.nan)
        wv[nm], pv[nm] = (within_b, pooled_b)
        res[nm] = {'within': float(num.sum() / den.sum()) if den.sum() else None, 'within_ci': ci(within_b), 'pooled': float(K.mean()), 'pooled_ci': ci(pooled_b)}
    for nm in sc:
        if nm == ref:
            continue
        res[nm]['d_within'] = None if res[ref]['within'] is None else res[ref]['within'] - res[nm]['within']
        res[nm]['d_within_ci'] = ci(wv[ref] - wv[nm])
        res[nm]['d_pooled'] = res[ref]['pooled'] - res[nm]['pooled']
        res[nm]['d_pooled_ci'] = ci(pv[ref] - pv[nm])
    num, den = pair_parts(y, sc[ref], cell, task)
    cells = np.unique(cell)
    both = sum((1 for c in cells if len(np.unique(y[cell == c])) == 2))
    res['_counts'] = {'n': int(len(y)), 'positives': int(y.sum()), 'tasks': int(len(tasks)), 'cells': int(len(cells)), 'cells_with_both': int(both), 'within_pairs': int(den.sum()), 'tasks_with_within_pairs': int((den > 0).sum())}
    return res

def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]

def sp(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    ra, rb = (rankdata(a), rankdata(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def auc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def partial_spearman(y, x, C):
    ry, rx = (rankdata(y), rankdata(x))
    R = np.column_stack([np.ones(len(y))] + [rankdata(C[:, j]) for j in range(C.shape[1])])
    ey = ry - R @ np.linalg.lstsq(R, ry, rcond=None)[0]
    ex = rx - R @ np.linalg.lstsq(R, rx, rcond=None)[0]
    return np.nan if ey.std() < 1e-09 or ex.std() < 1e-09 else float(np.corrcoef(ey, ex)[0, 1])

def wk(y, s, kc, ii):
    num = den = 0.0
    for k in np.unique(kc[ii]):
        jj = ii[kc[ii] == k]
        if len(jj) >= 3:
            c = sp(y[jj], s[jj])
            if np.isfinite(c):
                num += c * len(jj)
                den += len(jj)
    return num / den if den else np.nan

def boot_cell(idx, g, fns, ref, B=B, seed=SEED, need_both=None):
    idx = np.asarray(idx)
    ug = np.unique(g[idx])
    by = {u: idx[g[idx] == u] for u in ug}
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in fns}
    diffs = {k: [] for k in fns if k != ref}
    for _ in range(B):
        ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug), replace=True)])
        if need_both is not None and len(np.unique(need_both[ii])) < 2:
            continue
        v = {k: f(ii) for k, f in fns.items()}
        for k in fns:
            vals[k].append(v[k])
            if k != ref:
                diffs[k].append(v[ref] - v[k])
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))] if np.isfinite(x).any() else [None, None]
    est = {k: f(idx) for k, f in fns.items()}
    out = {k: {'est': est[k], 'ci': ci(np.array(vals[k], float))} for k in fns}
    for k in diffs:
        out[k]['ref_minus_row'] = est[ref] - est[k]
        out[k]['diff_ci'] = ci(np.array(diffs[k], float))
    return out
