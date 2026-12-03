"""Task-resampled score comparisons."""
from . import public_data
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
NB = 4000

def rankprob(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = a[:, None] - b[None, :]
    return ((c > 0) + 0.5 * (c == 0)).mean()

def contrast_by_task(d, m, hi, lo):
    out = {}
    for t, g in d.groupby("task", observed=True):
        a = g.loc[g.arm.eq(hi), m].dropna()
        b = g.loc[g.arm.eq(lo), m].dropna()
        if len(a) and len(b):
            out[t] = rankprob(a, b)
    return pd.Series(out, dtype=float)

def boot_tasks(tasks, seed):
    g = np.random.default_rng(seed)
    return [tasks[g.integers(len(tasks), size=len(tasks))] for _ in range(NB)]

def summ(v, draws):
    v = np.asarray(v, float)
    return v.mean(), *np.quantile(draws, [0.025, 0.975])

def contrast(d, m, hi, lo, seed=11):
    s = contrast_by_task(d, m, hi, lo)
    if s.empty:
        return (np.nan,) * 3 + (0,)
    t = s.to_numpy()
    g = np.random.default_rng(seed)
    draws = t[g.integers(len(t), size=(NB, len(t)))].mean(axis=1)
    return (*summ(t, draws), len(t))

def pooled_auc(d, m, mask=None, seed=12):
    z = d if mask is None else d[mask]
    z = z.dropna(subset=[m, "bent"])
    y = z.bent.eq(1)
    if y.nunique() < 2:
        return (np.nan,) * 3 + (int(y.sum()), int((~y).sum()))
    point = roc_auc_score(y, z[m])
    tasks = z.task.unique()
    by = {t: g for t, g in z.groupby("task", observed=True)}
    vals = []
    for draw in boot_tasks(tasks, seed):
        b = public_data.concat([by[t] for t in draw])
        if b.bent.nunique() == 2:
            vals.append(roc_auc_score(b.bent.eq(1), b[m]))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return point, lo, hi, int(y.sum()), int((~y).sum())

def paired_auc(d, m1, m2, mask=None, seed=13):
    z = d if mask is None else d[mask]
    z = z.dropna(subset=[m1, m2, "bent"])
    y = z.bent.eq(1)
    point = roc_auc_score(y, z[m1]) - roc_auc_score(y, z[m2])
    by = {t: g for t, g in z.groupby("task", observed=True)}
    vals = []
    for draw in boot_tasks(z.task.unique(), seed):
        b = public_data.concat([by[t] for t in draw])
        if b.bent.nunique() == 2:
            vals.append(roc_auc_score(b.bent.eq(1), b[m1]) - roc_auc_score(b.bent.eq(1), b[m2]))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return point, lo, hi, len(z), int(y.sum())

