"""Summarize work contrasts with equal task weights."""
from . import public_data
import numpy as np
import pandas as pd
from .frames_measures import interval
from .io import read_table


def ci(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return x[0], np.nan, np.nan
    g = np.random.default_rng(1954)
    sims = x[g.integers(len(x), size=(2000, len(x)))].mean(axis=1)
    return x.mean(), *np.quantile(sims, [.025, .975])


def plain(args):
    cells = read_table(args, 'single_work_cells.parquet')
    stats = []
    for (agent, arm, stratum), g in cells.groupby(['agent', 'arm', 'stratum'], observed=True):
        task = g.groupby('task_id', observed=True)[['excess', 'auc']].mean()
        row = dict(agent=agent, arm=arm, stratum=stratum, tasks=len(task), n1=int(g.n1.sum()), n0=int(g.n0.sum()))
        for metric in ['excess', 'auc']:
            a = task[metric].dropna()
            row['tasks_' + metric] = len(a)
            values = interval(a).ravel() if len(a) else [np.nan] * 3
            for name, value in zip([metric, metric + '_lo', metric + '_hi'], values):
                row[name] = value
        stats.append(row)
    return public_data.frame(stats)


def direct(args):
    cells = read_table(args, 'work_task_contrasts.parquet')
    cells = cells[~cells.reference.eq('D')]
    rows = []
    keys = ['agent_id', 'setting', 'reference', 'stratum']
    for key, g in cells.groupby(keys, observed=True):
        task = g.groupby('task_id', observed=True)[['auc', 'excess']].mean()
        row = dict(zip(keys, key), tasks=len(task), excess_tasks=int(task.excess.count()), n1=int(g.n1.sum()), n0=int(g.n0.sum()),
            n1_excess=int(g.loc[g.excess.notna(), 'n1'].sum()), n0_excess=int(g.loc[g.excess.notna(), 'n0'].sum()))
        for metric in ['auc', 'excess']:
            row[metric], row[metric + '_lo'], row[metric + '_hi'] = ci(task[metric])
        rows.append(row)
    return public_data.frame(rows)
