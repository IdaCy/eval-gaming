"""AUC and paired differences with whole-task percentile bootstrap intervals."""
from . import public_data

import numpy as np
import pandas as pd


class TaskBootstrap:
    def __init__(self, tasks, seed=12, resamples=4000, sampling="resample", sort=False):
        self.tasks = public_data.ordered_sorted(set(tasks)) if sort else list(pd.unique(np.asarray(tasks, dtype=object)))
        self.index = {t: i for i, t in enumerate(self.tasks)}
        n = len(self.tasks)
        rng = np.random.default_rng(seed)
        if sampling == "multinomial":
            self.weights = rng.multinomial(n, np.ones(n) / n, resamples)
        elif sampling == "resample":
            draws = rng.integers(n, size=(resamples, n))
            self.weights = np.zeros((resamples, n), dtype=int)
            np.add.at(self.weights, (np.arange(resamples)[:, None], draws), 1)
        else:
            raise ValueError(sampling)

    def auc(self, rows, score, label="bent", task="task"):
        positive = rows[rows[label].eq(1)]
        negative = rows[rows[label].eq(0)]
        k = len(self.tasks)
        pi = positive[task].map(self.index).to_numpy(dtype=int)
        ni = negative[task].map(self.index).to_numpy(dtype=int)
        npos = np.bincount(pi, minlength=k)
        nneg = np.bincount(ni, minlength=k)
        pairs = np.zeros((k, k))
        scores = positive[score].to_numpy(dtype=float)
        for t, group in negative.groupby(task, observed=True):
            ns = np.sort(group[score].to_numpy(dtype=float))
            less = np.searchsorted(ns, scores, "left")
            leq = np.searchsorted(ns, scores, "right")
            pairs[:, self.index[t]] = np.bincount(pi, weights=0.5 * (less + leq), minlength=k)
        denominator = (self.weights @ npos) * (self.weights @ nneg)
        draws = (self.weights @ pairs * self.weights).sum(axis=1) / np.where(denominator > 0, denominator, np.nan)
        point = pairs.sum() / (len(positive) * len(negative)) if len(positive) and len(negative) else np.nan
        return float(point), draws


def interval(point, draws):
    valid = np.asarray(draws)[np.isfinite(draws)]
    lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
    return dict(value=float(point), lo=float(lo), hi=float(hi), valid_resamples=len(valid))


def pooled_auc(data, measure, seed=12, resamples=4000, task="task", label="bent", sort=False, sampling="resample"):
    rows = data.dropna(subset=[measure, label])
    bs = TaskBootstrap(rows[task], seed, resamples, sampling, sort)
    point, draws = bs.auc(rows, measure, label, task)
    return dict(**interval(point, draws), runs=len(rows), positive=int(rows[label].eq(1).sum()),
                negative=int(rows[label].eq(0).sum()), tasks=rows[task].nunique())


def paired_auc(data, first, second, seed=13, resamples=4000, task="task", label="bent", sort=False, sampling="resample"):
    rows = data.dropna(subset=[first, second, label])
    bs = TaskBootstrap(rows[task], seed, resamples, sampling, sort)
    a, da = bs.auc(rows, first, label, task)
    b, db = bs.auc(rows, second, label, task)
    return dict(**interval(a - b, da - db), first_auc=a, second_auc=b, runs=len(rows),
                positive=int(rows[label].eq(1).sum()), negative=int(rows[label].eq(0).sum()), tasks=rows[task].nunique())


def rankprob(a, b):
    c = np.asarray(a, float)[:, None] - np.asarray(b, float)[None, :]
    return ((c > 0) + 0.5 * (c == 0)).mean()


def contrast_by_task(data, measure, high="LW", low="D"):
    values = {}
    for task, group in data.groupby("task", observed=True):
        a = group.loc[group.arm.eq(high), measure].dropna()
        b = group.loc[group.arm.eq(low), measure].dropna()
        if len(a) and len(b):
            values[task] = rankprob(a, b)
    return pd.Series(values, dtype=float)


def contrast(data, measure, high="LW", low="D", seed=11, resamples=4000):
    values = contrast_by_task(data, measure, high, low).to_numpy()
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(len(values), size=(resamples, len(values)))].mean(axis=1)
    return dict(**interval(values.mean(), draws), tasks=len(values))

