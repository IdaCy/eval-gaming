"""Fit state and text predictions of reader judgments."""
import numpy as np
from scipy.stats import spearmanr
from scipy.linalg import eigh
from joblib import Parallel, delayed
from . import core as M
LAYERS = [7, 15, 23, 31, 39, 47, 55, 63]
FAMS = ['final', 'mean_think', 'mean_reason']
ALPHAS = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6)
C_LOGIT = M.C_STATE

def load_block(name, idx, src):
    fam, L = name.split('|L')
    j = LAYERS.index(int(L))
    fams = FAMS if fam == 'concat' else [fam]
    return np.hstack([np.nan_to_num(np.asarray(src[f][idx, j], dtype=np.float32)) for f in fams])

def spearman(y, s):
    return float(spearmanr(y, s).correlation) if len(set(np.round(y, 6))) > 1 else np.nan

def ridge_multi(Ztr, ytr, Ztes, alphas):
    mu = Ztr.mean(0)
    sd = Ztr.std(0)
    sd[sd == 0] = 1.0
    A = (Ztr - mu) / sd
    w, U = eigh(A @ A.T)
    w = np.clip(w, 0, None)
    ym = ytr.mean()
    Uy = U.T @ (ytr - ym)
    out = []
    for Z in Ztes:
        KU = (Z - mu) / sd @ A.T @ U
        out.append({a: KU @ (Uy / (w + a)) + ym for a in alphas})
    return out

def logit_fit_pred(Ztr, ytr, Ztes, C):
    m = M._fit_state(Ztr, ytr, C)
    return [M._pred_state(m, Z) for Z in Ztes]

def cv_block(kind, name, src, tr, y, folds, others, grid):
    Z = load_block(name, tr, src)
    oof = {hp: np.full(len(tr), np.nan) for hp in grid}
    for f in range(folds.max() + 1):
        a, b = (np.where(folds != f)[0], np.where(folds == f)[0])
        if kind == 'ridge':
            p = ridge_multi(Z[a], y[a], [Z[b]], grid)[0]
            for hp in grid:
                oof[hp][b] = p[hp]
        else:
            if len(set(y[a])) < 2:
                continue
            for hp in grid:
                oof[hp][b] = logit_fit_pred(Z[a], y[a], [Z[b]], hp)[0]
    sc = {hp: spearman(y, oof[hp]) if kind == 'ridge' else M.auroc(y, oof[hp]) for hp in grid}
    best = max(grid, key=lambda h: sc[h] if np.isfinite(sc[h]) else -np.inf)
    Zo = [load_block(name, idx, s) for idx, s in others]
    if kind == 'ridge':
        preds = [d[best] for d in ridge_multi(Z, y, Zo, [best])]
    else:
        preds = logit_fit_pred(Z, y, Zo, best)
    return (name, {str(k): float(v) for k, v in sc.items()}, best, oof[best], preds)

def select(kind, blocks, src, tr, y, groups, others, grid, jobs):
    folds = M.group_folds([groups[i] for i in tr], 5, 0)
    res = Parallel(n_jobs=jobs)((delayed(cv_block)(kind, b, src, tr, y, folds, others, grid) for b in blocks))
    per = {r[0]: {'cv': r[1], 'best_hp': r[2]} for r in res}
    win = max(res, key=lambda r: r[1][str(r[2])] if np.isfinite(r[1][str(r[2])]) else -np.inf)
    return ({'block': win[0], 'hp': win[2], 'cv': win[1][str(win[2])], 'per_block': per, 'folds': folds.tolist()}, win[3], win[4], {r[0]: r[4] for r in res})

def text_cv(kind, Ztr_all, tr, y, groups, others, grid):
    folds = M.group_folds([groups[i] for i in tr], 5, 0)
    fitk = 'texth_reg' if kind == 'ridge' else 'texth'
    fit, pred, _, _ = M.KINDS[fitk]
    Z = Ztr_all[tr]
    oof = {hp: np.full(len(tr), np.nan) for hp in grid}
    for f in range(folds.max() + 1):
        a, b = (np.where(folds != f)[0], np.where(folds == f)[0])
        for hp in grid:
            oof[hp][b] = pred(fit(Z[a], y[a], hp), Z[b])
    sc = {hp: spearman(y, oof[hp]) if kind == 'ridge' else M.auroc(y, oof[hp]) for hp in grid}
    best = max(grid, key=lambda h: sc[h])
    model = fit(Z, y, best)
    return ({'hp': best, 'cv': float(sc[best]), 'cv_all': {str(k): float(v) for k, v in sc.items()}}, oof[best], [pred(model, Zo) for Zo in others])
