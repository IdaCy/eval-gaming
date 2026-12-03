"""Aggregate work predictions within matched cells and then tasks."""
from . import public_data
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .frames_features import K, WORK, add_points, interval


def contrasts(predictions):
    rows = []
    columns = ["agent_id", "setting", "reference", "stratum", "task_id", "cell"]
    for key, h in predictions.groupby(columns, observed=True):
        pos = h.y.eq(1).to_numpy()
        n1, n0 = int(pos.sum()), int((~pos).sum())
        if not n1 or not n0:
            continue
        auc = (rankdata(h.classifier)[pos].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)
        rows.append(dict(zip(columns, key), auc=auc, excess=h.loc[pos, "flag"].mean() - h.loc[~pos, "flag"].mean(), n1=n1, n0=n0))
    return public_data.frame(rows)


def summarize(predictions):
    cells = contrasts(predictions)
    rows = []
    keys = ["agent_id", "setting", "reference", "stratum"]
    for key, g in cells.groupby(keys, observed=True):
        task = g.groupby("task_id", observed=True)[["excess", "auc"]].mean()
        row = dict(zip(keys, key), tasks=len(task), n1=int(g.n1.sum()), n0=int(g.n0.sum()))
        for metric in ["excess", "auc"]:
            a = task[metric].dropna()
            row["tasks_" + metric] = len(a)
            values = interval(a).ravel() if len(a) else [np.nan] * 3
            for name, value in zip([metric, metric + "_lo", metric + "_hi"], values):
                row[name] = value
        rows.append(row)
    return public_data.frame(rows)


def matched_pairs(predictions):
    z = predictions.copy()
    z["ident"] = z[K].astype(str).agg("|".join, axis=1)
    rates = []
    for (agent, stratum, arm, task_id, cell), g in z.groupby(["agent_id", "stratum", "setting", "task_id", "cell"], observed=True):
        a, b = g[g.y.eq(1)], g[g.y.eq(0)]
        if len(a) and len(b):
            rates.append(dict(agent=agent, stratum=stratum, arm=arm, task_id=task_id, cell=cell, refs=tuple(public_data.ordered_sorted(b.ident)), n=len(a), n0=len(b), excess=a.flag.mean() - b.flag.mean()))
    rates = public_data.frame(rates)
    points = []
    for label, evaluation, control, stratum in WORK:
        t = rates[rates.stratum.eq(stratum)]
        keys = ["agent", "task_id", "cell", "refs"]
        joined = t[t.arm.eq(evaluation)].merge(t[t.arm.eq(control)], on=keys, suffixes=("_i", "_c"), validate="one_to_one")
        for agent, g in joined.groupby("agent", observed=True):
            task = g.groupby("task_id", observed=True)[["excess_c", "excess_i"]].mean()
            add_points(points, "work", agent, label, ["C", "I"], task, [g.n_c.sum(), g.n_i.sum()])
            points[-1]["deployment_runs"] = points[-2]["deployment_runs"] = int(g.n0_i.sum())
    return public_data.frame(points)
