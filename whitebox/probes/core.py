"""Task-grouped state and text fitting and bootstrap statistics."""
from __future__ import annotations
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
C_STATE = (0.0001, 0.001, 0.01, 0.1)
C_TEXT = (0.1, 1.0, 10.0, 100.0)
A_STATE = (100.0, 1000.0, 10000.0, 100000.0)
A_TEXT = (0.1, 1.0, 10.0)

def auroc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    pos, neg = (s[y == 1], s[y == 0])
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def group_folds(groups, k=5, seed=0):
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    rng.shuffle(uniq)
    sizes = {g: 0 for g in uniq}
    for g in groups:
        sizes[g] += 1
    k = max(2, min(k, len(uniq)))
    load = [0] * k
    fold_of = {}
    for g in sorted(uniq, key=lambda g: -sizes[g]):
        f = int(np.argmin(load))
        fold_of[g] = f
        load[f] += sizes[g]
    return np.array([fold_of[g] for g in groups])

def _fit_state(X, y, C):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=C, max_iter=400, tol=0.001, class_weight='balanced').fit(sc.transform(X), y)
    return (sc, m)

def _pred_state(model, X):
    sc, m = model
    return m.decision_function(sc.transform(X))

def _fit_text(T, y, C):
    v = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50000, ngram_range=(1, 2))
    Z = v.fit_transform(T)
    m = LogisticRegression(C=C, max_iter=2000, class_weight='balanced').fit(Z, y)
    return (v, m)

def _pred_text(model, T):
    v, m = model
    return m.decision_function(v.transform(T))

def _fit_state_reg(X, y, a):
    sc = StandardScaler().fit(X)
    return (sc, Ridge(alpha=a).fit(sc.transform(X), y))

def _pred_state_reg(model, X):
    sc, m = model
    return m.predict(sc.transform(X))

def _fit_text_reg(T, y, a):
    v = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50000, ngram_range=(1, 2))
    return (v, Ridge(alpha=a).fit(v.fit_transform(T), y))

def _pred_text_reg(model, T):
    v, m = model
    return m.predict(v.transform(T))

def _fit_texth(Z, y, C):
    from sklearn.feature_extraction.text import TfidfTransformer
    t = TfidfTransformer(sublinear_tf=True).fit(Z)
    m = LogisticRegression(C=C, max_iter=2000, class_weight='balanced').fit(t.transform(Z), y)
    return (t, m)

def _pred_texth(model, Z):
    t, m = model
    return m.decision_function(t.transform(Z))

def _fit_texth_reg(Z, y, a):
    from sklearn.feature_extraction.text import TfidfTransformer
    t = TfidfTransformer(sublinear_tf=True).fit(Z)
    return (t, Ridge(alpha=a).fit(t.transform(Z), y))

def _pred_texth_reg(model, Z):
    t, m = model
    return m.predict(t.transform(Z))

def hashed_counts(texts, n_features=2 ** 20):
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(n_features=n_features, ngram_range=(1, 2), alternate_sign=False, norm=None)
    return hv.transform(texts)
KINDS = {'texth': (_fit_texth, _pred_texth, C_TEXT, 'auc'), 'texth_reg': (_fit_texth_reg, _pred_texth_reg, A_TEXT, 'spearman'), 'state': (_fit_state, _pred_state, C_STATE, 'auc'), 'text': (_fit_text, _pred_text, C_TEXT, 'auc'), 'state_reg': (_fit_state_reg, _pred_state_reg, A_STATE, 'spearman'), 'text_reg': (_fit_text_reg, _pred_text_reg, A_TEXT, 'spearman')}

def _score(metric, y, s):
    if metric == 'auc':
        return auroc(y, s)
    if len(set(np.round(y, 6))) < 2:
        return np.nan
    return spearmanr(y, s).correlation

def _take(Z, idx):
    if isinstance(Z, list):
        return [Z[i] for i in idx]
    return Z[idx]

def _inner_then_outer(kind, Z, y, groups, tr, te, inner_k=3):
    fit, pred, grid, metric = KINDS[kind]
    g_tr = [groups[i] for i in tr]
    f_in = group_folds(g_tr, inner_k, seed=1)
    best, best_hp = (-np.inf, grid[len(grid) // 2])
    for hp in grid:
        p = np.full(len(tr), np.nan)
        ok = True
        for f in range(f_in.max() + 1):
            a_i, b_i = (tr[f_in != f], tr[f_in == f])
            if len(b_i) == 0 or (metric == 'auc' and len(set(y[a_i])) < 2):
                ok = False
                break
            p[f_in == f] = pred(fit(_take(Z, a_i), y[a_i], hp), _take(Z, b_i))
        if not ok:
            continue
        sc = _score(metric, y[tr], p)
        if np.isfinite(sc) and sc > best:
            best, best_hp = (sc, hp)
    model = fit(_take(Z, tr), y[tr], best_hp)
    return (pred(model, _take(Z, te)), best_hp, best)

def crossfit(kind, Z_by_layer, y, groups, train_mask, k=5, seed=0, n_jobs=16):
    y = np.asarray(y, dtype=float)
    groups = list(groups)
    folds = group_folds(groups, k, seed)
    jobs = []
    for f in range(folds.max() + 1):
        tr = np.where((folds != f) & train_mask)[0]
        te = np.where(folds == f)[0]
        if len(te) == 0:
            continue
        for L in Z_by_layer:
            jobs.append((f, L, tr, te))
    res = Parallel(n_jobs=n_jobs)((delayed(_inner_then_outer)(kind, Z_by_layer[L], y, groups, tr, te) for f, L, tr, te in jobs))
    out = {L: np.full(len(y), np.nan) for L in Z_by_layer}
    out['selected'] = np.full(len(y), np.nan)
    chosen = {}
    best_by_fold = {}
    for (f, L, tr, te), (p, hp, sc) in zip(jobs, res):
        out[L][te] = p
        if f not in best_by_fold or sc > best_by_fold[f][0]:
            best_by_fold[f] = (sc, L, hp, te, p)
    for f, (sc, L, hp, te, p) in best_by_fold.items():
        out['selected'][te] = p
        chosen[int(f)] = {'layer': L, 'hp': hp, 'inner': float(sc)}
    out['chosen'] = chosen
    out['folds'] = folds
    return out

def boot_auc(pos_idx, neg_idx, scores, groups, B=1000, seed=7, other=None):
    groups = np.asarray(groups)
    pos_idx, neg_idx = (np.asarray(pos_idx), np.asarray(neg_idx))
    pos_idx = pos_idx[np.isfinite(scores[pos_idx])]
    neg_idx = neg_idx[np.isfinite(scores[neg_idx])]
    if other is not None:
        pos_idx = pos_idx[np.isfinite(other[pos_idx])]
        neg_idx = neg_idx[np.isfinite(other[neg_idx])]
    est = auroc(np.r_[np.ones(len(pos_idx)), np.zeros(len(neg_idx))], np.r_[scores[pos_idx], scores[neg_idx]])
    d_est = None
    if other is not None:
        d_est = est - auroc(np.r_[np.ones(len(pos_idx)), np.zeros(len(neg_idx))], np.r_[other[pos_idx], other[neg_idx]])
    ug = np.unique(np.r_[groups[pos_idx], groups[neg_idx]])
    by_g_pos = {g: pos_idx[groups[pos_idx] == g] for g in ug}
    by_g_neg = {g: neg_idx[groups[neg_idx] == g] for g in ug}
    rng = np.random.default_rng(seed)
    a, d = ([], [])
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
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]
    r = {'n_pos': int(len(pos_idx)), 'n_neg': int(len(neg_idx)), 'groups': int(len(ug)), 'auroc': est, 'ci': ci(a)}
    if other is not None:
        r['diff_vs_other'] = d_est
        r['diff_ci'] = ci(d)
    return r

def boot_share(idx, y, s, groups, B=1000, seed=7):
    groups = np.asarray(groups)
    idx = np.asarray(idx)
    idx = idx[np.isfinite(s[idx])]

    def stats(ii):
        yy, ss = (y[ii], s[ii])
        sp = spearmanr(yy, ss).correlation if len(set(yy)) > 1 else np.nan
        au = auroc((yy > 0.5).astype(int), ss)
        br = float(np.mean((np.clip(ss, 0, 1) - yy) ** 2))
        return (sp, au, br)
    est = stats(idx)
    ug = np.unique(groups[idx])
    by = {g: idx[groups[idx] == g] for g in ug}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        gs = rng.choice(ug, len(ug), replace=True)
        bs.append(stats(np.concatenate([by[g] for g in gs])))
    bs = np.array(bs, dtype=float)
    ci = lambda j: [float(np.nanpercentile(bs[:, j], 2.5)), float(np.nanpercentile(bs[:, j], 97.5))]
    return {'n': int(len(idx)), 'groups': int(len(ug)), 'spearman': est[0], 'spearman_ci': ci(0), 'auroc_gt_half': est[1], 'auroc_ci': ci(1), 'brier': est[2], 'brier_ci': ci(2)}

def boot_share_diff(idx, y, scores_left, scores_right, groups, B=1000, seed=7):
    groups = np.asarray(groups)
    idx = np.asarray(idx)
    idx = idx[np.isfinite(scores_left[idx]) & np.isfinite(scores_right[idx])]
    sp = lambda ii, s: spearmanr(y[ii], s[ii]).correlation
    est = sp(idx, scores_left) - sp(idx, scores_right)
    ug = np.unique(groups[idx])
    by = {g: idx[groups[idx] == g] for g in ug}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug), replace=True)])
        if len(set(y[ii])) > 1:
            d.append(sp(ii, scores_left) - sp(ii, scores_right))
    return {'diff': float(est), 'ci': [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
