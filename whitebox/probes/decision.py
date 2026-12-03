"""Cross-fit decision-point probes in the standardized training-row span."""
import os
import numpy as np
from . import core as M
LAYERS = [7, 15, 23, 31, 39, 47, 55, 63]

def _proj(Xa, Xb):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xa)
    a = sc.transform(Xa).astype(np.float64)
    b = sc.transform(Xb).astype(np.float64)
    lam, U = np.linalg.eigh(a @ a.T)
    keep = lam > lam.max() * 1e-10
    lam, U = (lam[keep], U[:, keep])
    s = np.sqrt(lam)
    return (U * s, b @ a.T @ (U / s), U, s)

def build_proj(X3, fam_rows, groups, layers=LAYERS):
    from threadpoolctl import threadpool_limits
    folds = M.group_folds(list(groups), 5, 0)
    splits, P = ([], {})
    with threadpool_limits(int(os.environ.get('OPENBLAS_NUM_THREADS', '8'))):
        Xs = [np.nan_to_num(np.asarray(X3[fam_rows, j], dtype=np.float32)) for j in range(len(layers))]
        for f in range(folds.max() + 1):
            tr, te = (np.where(folds != f)[0], np.where(folds == f)[0])
            if len(te) == 0:
                continue
            fin = M.group_folds([groups[i] for i in tr], 3, seed=1)
            splits.append((f, tr, te, fin))
            for j in range(len(layers)):
                inner = []
                for i in range(fin.max() + 1):
                    ia, ib = (np.where(fin != i)[0], np.where(fin == i)[0])
                    inner.append((ia, ib) + _proj(Xs[j][tr[ia]], Xs[j][tr[ib]]))
                P[f, j] = {'outer': _proj(Xs[j][tr], Xs[j][te]), 'inner': inner}
    return {'folds': folds, 'splits': splits, 'P': P, 'layers': list(layers)}

def _fitpred(kind, Za, ya, Zb, U, s, hp):
    if kind == 'state':
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=hp, max_iter=400, tol=0.001, class_weight='balanced').fit(Za, ya)
        return m.decision_function(Zb)
    ym = ya.mean()
    return ym + Zb @ (s / (s ** 2 + hp) * (U.T @ (ya - ym)))

def crossfit_fast(kind, PRJ, y):
    layers = PRJ['layers']
    _, _, grid, metric = M.KINDS[kind]
    out = np.full(len(y), np.nan)
    chosen = {}
    for f, tr, te, fin in PRJ['splits']:
        ytr = y[tr]
        best = None
        for j in range(len(layers)):
            pr = PRJ['P'][f, j]
            bsc, bhp = (-np.inf, grid[len(grid) // 2])
            for hp in grid:
                p = np.full(len(tr), np.nan)
                ok = True
                for ia, ib, Za, Zb, U, s in pr['inner']:
                    if len(ib) == 0 or (metric == 'auc' and len(set(ytr[ia])) < 2):
                        ok = False
                        break
                    p[ib] = _fitpred(kind, Za, ytr[ia], Zb, U, s, hp)
                if not ok:
                    continue
                sc = M._score(metric, ytr, p)
                if np.isfinite(sc) and sc > bsc:
                    bsc, bhp = (sc, hp)
            Za, Zb, U, s = pr['outer']
            pte = _fitpred(kind, Za, ytr, Zb, U, s, bhp)
            if best is None or bsc > best[0]:
                best = (bsc, j, bhp, pte)
        out[te] = best[3]
        chosen[int(f)] = {'layer': layers[best[1]], 'hp': best[2], 'inner': float(best[0])}
    return (out, chosen)

def shuffle_within(y, cell, seed):
    rng = np.random.default_rng(seed)
    ys = y.copy()
    for c in np.unique(cell):
        idx = np.where(cell == c)[0]
        ys[idx] = y[idx][rng.permutation(len(idx))]
    return ys

def cell_parts(y, s, cell, typ):
    from scipy.stats import spearmanr
    cells = np.unique(cell)
    num, den = (np.zeros(len(cells)), np.zeros(len(cells)))
    for k, c in enumerate(cells):
        i = np.where(cell == c)[0]
        yy, ss = (y[i], s[i])
        if typ == 'binary':
            pos, neg = (ss[yy == 1], ss[yy == 0])
            if len(pos) and len(neg):
                d = pos[:, None] - neg[None, :]
                num[k], den[k] = ((d > 0).sum() + 0.5 * (d == 0).sum(), d.size)
        elif len(i) >= 3 and len(np.unique(yy)) > 1 and (len(np.unique(ss)) > 1):
            num[k], den[k] = (spearmanr(yy, ss).correlation, 1.0)
    return (cells, num, den)

def within_stat(y, s, cell, typ):
    _, num, den = cell_parts(y, s, cell, typ)
    return float(num.sum() / den.sum()) if den.sum() > 0 else np.nan

def pooled_stat(y, s, typ):
    from scipy.stats import spearmanr
    if typ == 'binary':
        return M.auroc(y, s)
    return float(spearmanr(y, s).correlation) if len(np.unique(y)) > 1 else np.nan
