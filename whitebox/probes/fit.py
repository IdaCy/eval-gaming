"""Select state or text features by task-grouped cross-validation."""
import numpy as np
from joblib import Parallel, delayed
from . import core as M

def cv(kind, Z, y, groups, idx, seed=0):
    g = [groups[i] for i in idx]
    folds = M.group_folds(g, 5, seed)
    fit, pred, grid, _ = M.KINDS[kind]
    best, oof = ((-np.inf, None, None), {})
    for name, Zf in Z.items():
        for hp in grid:
            p = np.full(len(idx), np.nan)
            for f in range(folds.max() + 1):
                a, b = (idx[folds != f], idx[folds == f])
                if len(set(y[a])) < 2:
                    continue
                p[folds == f] = pred(fit(M._take(Zf, a), y[a], hp), M._take(Zf, b))
            auc = M.auroc(y[idx], p)
            oof[name, hp] = p
            if np.isfinite(auc) and auc > best[0]:
                best = (auc, name, hp)
    return (best, oof)

def design_A(y, train, Z, groups, n_jobs=1):
    fit, pred, grid, _ = M.KINDS['state']
    tr_idx = np.where(train)[0]
    folds = M.group_folds([groups[i] for i in tr_idx], 5, 0)

    def one(name, hp):
        Zf = Z[name]
        p = np.full(len(tr_idx), np.nan)
        for f in range(folds.max() + 1):
            a, b = (tr_idx[folds != f], tr_idx[folds == f])
            if len(set(y[a])) < 2:
                continue
            p[folds == f] = pred(fit(M._take(Zf, a), y[a], hp), M._take(Zf, b))
        return (name, hp, p, M.auroc(y[tr_idx], p))
    res = Parallel(n_jobs=n_jobs)((delayed(one)(n, hp) for n in Z for hp in grid))
    best = (-np.inf, None, None, None)
    table = []
    for name, hp, p, auc in res:
        table.append({'feature': name, 'hp': hp, 'train_cv_auroc': auc})
        if np.isfinite(auc) and auc > best[0]:
            best = (auc, name, hp, p)
    auc, name, hp, p = best
    model = fit(M._take(Z[name], tr_idx), y[tr_idx], hp)
    s = pred(model, Z[name])
    s[tr_idx] = p
    return (s, model, {'feature': name, 'hp': hp, 'train_cv_auroc': auc, 'n_train': int(len(tr_idx)), 'n_train_pos': int(y[tr_idx].sum()), 'train_tasks': int(len(set((groups[i] for i in tr_idx)))), 'grid': table})
