"""Grouped cross-validation for linear state models."""
from __future__ import annotations
try:
    from .runtime import initialize
except ImportError:
    from runtime import initialize
initialize(2)
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
C_STATE = (0.0001, 0.001, 0.01, 0.1)
A_STATE = (100.0, 1000.0, 10000.0, 100000.0)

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

def _fit_state_reg(X, y, a):
    sc = StandardScaler().fit(X)
    return (sc, Ridge(alpha=a).fit(sc.transform(X), y))

def _pred_state_reg(model, X):
    sc, m = model
    return m.predict(sc.transform(X))
KINDS = {'state': (_fit_state, _pred_state, C_STATE, 'auc'), 'state_reg': (_fit_state_reg, _pred_state_reg, A_STATE, 'spearman')}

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
    """Select the penalty on training tasks, refit, and predict held-out tasks."""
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
    """Out-of-fold scores for EVERY row (rows outside train_mask are scored too, never trained on)."""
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
