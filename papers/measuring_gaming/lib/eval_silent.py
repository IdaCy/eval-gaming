"""Task-resampled probe statistics."""
from . import public_data
import numpy as np
from scipy.stats import rankdata
B = 2000
SEED = 7

def sp(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])

def wk(y, s, kc, ii):
    """Weight within-kind Spearman correlations by point count; require three points."""
    num = den = 0.0
    for k in public_data.ordered_unique(kc[ii]):
        jj = ii[kc[ii] == k]
        if len(jj) >= 3:
            c = sp(y[jj], s[jj])
            if np.isfinite(c):
                num += c * len(jj); den += len(jj)
    return num / den if den else np.nan

def boot_cell(idx, g, fns, ref, B=B, seed=SEED, need_both=None):
    """fns: name -> f(ii) -> value. Same task draws for every name; paired difference ref - name inside each draw."""
    idx = np.asarray(idx); ug = public_data.ordered_unique(g[idx]); by = {u: idx[g[idx] == u] for u in ug}
    rng = np.random.default_rng(seed); vals = {k: [] for k in fns}; diffs = {k: [] for k in fns if k != ref}
    for _ in range(B):
        ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug), replace=True)])
        if need_both is not None and len(public_data.ordered_unique(need_both[ii])) < 2:
            continue
        v = {k: f(ii) for k, f in fns.items()}
        for k in fns:
            vals[k].append(v[k])
            if k != ref:
                diffs[k].append(v[ref] - v[k])
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))] if np.isfinite(x).any() else [None, None]
    est = {k: f(idx) for k, f in fns.items()}
    out = {k: {"est": est[k], "ci": ci(np.array(vals[k], float))} for k in fns}
    for k in diffs:
        out[k]["ref_minus_row"] = est[ref] - est[k]; out[k]["diff_ci"] = ci(np.array(diffs[k], float))
    return out

