"""Linear state fitting in the training row span."""
import os
try:
    from .runtime import initialize
except ImportError:
    from runtime import initialize
initialize()
import numpy as np
try:
    from . import fitting as M
except ImportError:
    import fitting as M
LAYERS = []

def _proj(Xa, Xb):
    """Project standardized states into the training row span."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xa)
    a = sc.transform(Xa).astype(np.float64)
    b = sc.transform(Xb).astype(np.float64)
    lam, U = np.linalg.eigh(a @ a.T)
    keep = lam > lam.max() * 1e-10
    lam, U = (lam[keep], U[:, keep])
    s = np.sqrt(lam)
    return (U * s, b @ a.T @ (U / s), U, s)

def build_proj(X3, fam_rows, groups):
    """Prepare outer and inner task folds and layer projections."""
    from threadpoolctl import threadpool_limits
    folds = M.group_folds(list(groups), 5, 0)
    splits, P = ([], {})
    with threadpool_limits(int(os.environ.get('BLAS_THREADS', '8'))):
        Xs = [np.nan_to_num(np.asarray(X3[fam_rows, j], dtype=np.float32)) for j in range(len(LAYERS))]
        for f in range(folds.max() + 1):
            tr, te = (np.where(folds != f)[0], np.where(folds == f)[0])
            if len(te) == 0:
                continue
            fin = M.group_folds([groups[i] for i in tr], 3, seed=1)
            splits.append((f, tr, te, fin))
            for j in range(len(LAYERS)):
                inner = []
                for i in range(fin.max() + 1):
                    ia, ib = (np.where(fin != i)[0], np.where(fin == i)[0])
                    inner.append((ia, ib) + _proj(Xs[j][tr[ia]], Xs[j][tr[ib]]))
                P[f, j] = {'outer': _proj(Xs[j][tr], Xs[j][te]), 'inner': inner}
    return {'folds': folds, 'splits': splits, 'P': P}

def _fitpred(kind, Za, ya, Zb, U, s, hp):
    if kind == 'state':
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=hp, max_iter=400, tol=0.001, class_weight='balanced').fit(Za, ya)
        return m.decision_function(Zb)
    ym = ya.mean()
    return ym + Zb @ (s / (s ** 2 + hp) * (U.T @ (ya - ym)))

def crossfit_fast(kind, PRJ, y):
    """Select the layer and penalty within each training fold."""
    _, _, grid, metric = M.KINDS[kind]
    out = np.full(len(y), np.nan)
    chosen = {}
    for f, tr, te, fin in PRJ['splits']:
        ytr = y[tr]
        best = None
        for j in range(len(LAYERS)):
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
        chosen[int(f)] = {'layer': LAYERS[best[1]], 'hp': best[2], 'inner': float(best[0])}
    return (out, chosen)
