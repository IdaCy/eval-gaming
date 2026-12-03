"""Task-resampled score comparisons."""
from . import public_data
import numpy as np

def auroc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def boot_auc(pos_idx, neg_idx, scores, groups, B=1000, seed=7, other=None):
    """AUROC of pos vs neg rows with a group-cluster bootstrap; with `other` (second score array) also the paired
    difference scores - other."""
    groups = np.asarray(groups)
    pos_idx, neg_idx = np.asarray(pos_idx), np.asarray(neg_idx)
    pos_idx = pos_idx[np.isfinite(scores[pos_idx])]
    neg_idx = neg_idx[np.isfinite(scores[neg_idx])]
    if other is not None:
        pos_idx = pos_idx[np.isfinite(other[pos_idx])]
        neg_idx = neg_idx[np.isfinite(other[neg_idx])]
    est = auroc(np.r_[np.ones(len(pos_idx)), np.zeros(len(neg_idx))], np.r_[scores[pos_idx], scores[neg_idx]])
    d_est = None
    if other is not None:
        d_est = est - auroc(np.r_[np.ones(len(pos_idx)), np.zeros(len(neg_idx))], np.r_[other[pos_idx], other[neg_idx]])
    ug = public_data.ordered_unique(np.r_[groups[pos_idx], groups[neg_idx]])
    by_g_pos = {g: pos_idx[groups[pos_idx] == g] for g in ug}
    by_g_neg = {g: neg_idx[groups[neg_idx] == g] for g in ug}
    rng = np.random.default_rng(seed)
    a, d = [], []
    for _ in range(B):
        gs = rng.choice(ug, len(ug), replace=True)
        P = np.concatenate([by_g_pos[g] for g in gs])
        N = np.concatenate([by_g_neg[g] for g in gs])
        if len(P) == 0 or len(N) == 0:
            continue
        yy = np.r_[np.ones(len(P)), np.zeros(len(N))]
        v = auroc(yy, np.r_[scores[P], scores[N]])
        a.append(v)
        if other is not None:
            d.append(v - auroc(yy, np.r_[other[P], other[N]]))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]  # noqa
    r = {'n_pos': int(len(pos_idx)), 'n_neg': int(len(neg_idx)), 'groups': int(len(ug)), 'auroc': est, 'ci': ci(a)}
    if other is not None:
        r['diff_vs_other'] = d_est
        r['diff_ci'] = ci(d)
    return r

