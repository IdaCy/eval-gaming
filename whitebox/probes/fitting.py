"""Fit state and text classifiers with nested task-group cross-validation."""
from __future__ import annotations
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
C_STATE = (1e-4, 1e-3, 1e-2, 1e-1)
C_TEXT = (0.1, 1.0, 10.0, 100.0)
A_STATE = (1e2, 1e3, 1e4, 1e5)
A_TEXT = (0.1, 1.0, 10.0)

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
    m = LogisticRegression(C=C, max_iter=400, tol=1e-3, class_weight='balanced').fit(sc.transform(X), y)
    return sc, m

def _pred_state(model, X):
    sc, m = model
    return m.decision_function(sc.transform(X))

def _fit_text(T, y, C):
    v = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50000, ngram_range=(1, 2))
    Z = v.fit_transform(T)
    m = LogisticRegression(C=C, max_iter=2000, class_weight='balanced').fit(Z, y)
    return v, m

def _pred_text(model, T):
    v, m = model
    return m.decision_function(v.transform(T))

def _fit_state_reg(X, y, a):
    sc = StandardScaler().fit(X)
    return sc, Ridge(alpha=a).fit(sc.transform(X), y)

def _pred_state_reg(model, X):
    sc, m = model
    return m.predict(sc.transform(X))

def _fit_text_reg(T, y, a):
    v = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50000, ngram_range=(1, 2))
    return v, Ridge(alpha=a).fit(v.fit_transform(T), y)

def _pred_text_reg(model, T):
    v, m = model
    return m.predict(v.transform(T))

def _fit_texth(Z, y, C):
    from sklearn.feature_extraction.text import TfidfTransformer
    t = TfidfTransformer(sublinear_tf=True).fit(Z)
    m = LogisticRegression(C=C, max_iter=2000, class_weight='balanced').fit(t.transform(Z), y)
    return t, m

def _pred_texth(model, Z):
    t, m = model
    return m.decision_function(t.transform(Z))

def _fit_texth_reg(Z, y, a):
    from sklearn.feature_extraction.text import TfidfTransformer
    t = TfidfTransformer(sublinear_tf=True).fit(Z)
    return t, Ridge(alpha=a).fit(t.transform(Z), y)

def _pred_texth_reg(model, Z):
    t, m = model
    return m.predict(t.transform(Z))

def hashed_counts(texts, n_features=2 ** 20):
    """Word 1-2 gram counts hashed into n_features buckets (no labels, no fitting); IDF is fitted per fold."""
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(n_features=n_features, ngram_range=(1, 2), alternate_sign=False, norm=None)
    return hv.transform(texts)

KINDS = {'texth': (_fit_texth, _pred_texth, C_TEXT, 'auc'), 'texth_reg': (_fit_texth_reg, _pred_texth_reg, A_TEXT, 'spearman'),
         'state': (_fit_state, _pred_state, C_STATE, 'auc'), 'text': (_fit_text, _pred_text, C_TEXT, 'auc'),
         'state_reg': (_fit_state_reg, _pred_state_reg, A_STATE, 'spearman'),
         'text_reg': (_fit_text_reg, _pred_text_reg, A_TEXT, 'spearman')}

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
    """Pick the hyper-parameter by inner grouped CV on tr; refit on tr; predict te. Returns (pred_te, best_hp,
    best_inner_score)."""
    fit, pred, grid, metric = KINDS[kind]
    g_tr = [groups[i] for i in tr]
    f_in = group_folds(g_tr, inner_k, seed=1)
    best, best_hp = -np.inf, grid[len(grid) // 2]
    for hp in grid:
        p = np.full(len(tr), np.nan)
        ok = True
        for f in range(f_in.max() + 1):
            a_i, b_i = tr[f_in != f], tr[f_in == f]
            if len(b_i) == 0 or (metric == 'auc' and len(set(y[a_i])) < 2):
                ok = False
                break
            p[f_in == f] = pred(fit(_take(Z, a_i), y[a_i], hp), _take(Z, b_i))
        if not ok:
            continue
        sc = _score(metric, y[tr], p)
        if np.isfinite(sc) and sc > best:
            best, best_hp = sc, hp
    model = fit(_take(Z, tr), y[tr], best_hp)
    return pred(model, _take(Z, te)), best_hp, best

def crossfit(kind, Z_by_layer, y, groups, train_mask, k=5, seed=0, n_jobs=16):
    """Out-of-fold scores for EVERY row (rows outside train_mask are scored too, never trained on).

    Z_by_layer: {layer_name: array or list of texts} aligned with y. Returns {layer: oof scores, 'selected': oof scores
    from the layer with the best inner score per fold, 'chosen': per-fold (layer, hp)}."""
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
    res = Parallel(n_jobs=n_jobs)(delayed(_inner_then_outer)(kind, Z_by_layer[L], y, groups, tr, te)
                                  for f, L, tr, te in jobs)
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

