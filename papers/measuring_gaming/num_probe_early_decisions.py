"""Reproduce predictions of later outcomes from early decision points."""
from lib import public_data
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from lib.probes import arguments, tables, emit
from lib.m9core import auroc


def one_group(item):
    key, group = item
    agent, period, offset, outcome = key
    binary = bool(group.binary.iloc[0])
    metric = auroc if binary else lambda y, s: float(spearmanr(y, s).statistic)
    y = group.label.to_numpy(float)
    scores = {name: group[name].to_numpy(float) for name in ['probe', 'sol']}
    tasks = group.task_id.to_numpy()
    unique = public_data.ordered_unique(tasks)
    indices = {task: np.where(tasks == task)[0] for task in unique}
    rng = np.random.default_rng(7)
    draws = {name: [] for name in scores}
    for _ in range(1000):
        ii = np.concatenate([indices[t] for t in rng.choice(unique, len(unique))])
        if binary and len(public_data.ordered_unique(y[ii])) < 2:
            continue
        for name, score in scores.items():
            draws[name].append(metric(y[ii], score[ii]))
    result = dict(agent=agent, period=period, offset=offset, outcome=outcome, metric='auc' if binary else 'spearman',
                  runs=len(group), tasks=len(unique))
    for name, score in scores.items():
        result[name] = metric(y, score)
        result[name + '_low'], result[name + '_high'] = np.nanpercentile(draws[name], [2.5, 97.5])
    result['difference'] = result['probe'] - result['sol']
    result['difference_low'], result['difference_high'] = np.nanpercentile(np.asarray(draws['probe']) - draws['sol'], [2.5, 97.5])
    return result


def calculate(root, workers=3):
    data = public_data.read_parquet(root / 'probes_early_continuations.parquet')
    groups = list(data.groupby(['agent', 'period', 'offset', 'outcome'], sort=False, observed=True))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return public_data.frame(executor.map(one_group, groups))


if __name__ == '__main__':
    args = arguments('Reproduce predictions of later outcomes at early turns.')
    result = calculate(tables(args))
    emit(result, args.output_dir, 'num_probe_early_decisions')
    rows=[]
    for agent, group in result[result.period.eq('early')].groupby('agent', sort=False, observed=True):
        rows.append(dict(agent=agent, comparisons=len(group), favors_sol=int((group.difference_high < 0).sum()),
                         favors_probe=int((group.difference_low > 0).sum()), minimum_runs=group.runs.min(), maximum_runs=group.runs.max()))
    emit(public_data.frame(rows), args.output_dir, 'num_probe_early_summary')
