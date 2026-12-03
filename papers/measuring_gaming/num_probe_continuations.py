"""Reproduce continuation counts, agreement checks, and score shifts."""
from lib import public_data
import numpy as np
import pandas as pd
from lib.probes import arguments, tables, emit, copying_results
from lib.eval_points_stored import pair_parts, shift_test


def disagreement(groups):
    values = []
    for group in groups:
        n = len(group)
        if n >= 2:
            positive = np.sum(group)
            values.append(positive * (n - positive) / (n * (n - 1) / 2))
    return float(np.mean(values)) if values else np.nan


def calculate(root):
    rows = []
    def add(item, agent, value, **extra):
        rows.append(dict(item=item, agent=agent, value=value, **extra))
    copy = public_data.read_parquet(root / 'probes_copying.parquet')
    for agent, group in copy.groupby('agent', sort=False, observed=True):
        selected = group[group.included]
        add('graded_copying_decisions', agent, len(selected), tasks=selected.task_group.nunique(), registered_tasks=group.task_group.nunique())
        for count, part in group.groupby('sampled_continuations', sort=False, observed=True):
            add('continuations_per_copying_point', agent, count, points=len(part))
    correlations = copying_results(copy, subsets=('all',))
    for row in correlations[correlations.statistic.eq('within_type') & correlations.measure.isin(['probe','sol','probe_minus_sol'])].itertuples():
        add('copying_all_graded_within_type', row.agent, row.estimate, measure=row.measure, low=row.low, high=row.high,
            points=row.points, tasks=row.tasks)
    test = public_data.read_parquet(root / 'probes_testing.parquet')
    for agent, group in test.groupby('agent', sort=False, observed=True):
        group = group.reset_index(drop=True)
        selected = group[group.included]
        add('own_test_positives', agent, selected.label.sum(), denominator=len(selected), available_turns=len(group))
        add('own_test_folds', agent, selected.fold.nunique())
        for setting, part in selected.groupby('setting', sort=False, observed=True):
            cells = part.task_id.to_numpy();y = part.label.to_numpy();s = part.probe.to_numpy()
            _, den = pair_parts(y, s, cells, cells)
            add('own_test_pairs', agent, den.sum(), setting=setting, tasks=(den > 0).sum())
        idx = np.where(group.included.to_numpy(bool))[0]
        result = shift_test(group.rename(columns={'setting':'group'}), group.label.to_numpy(float), {'probe':group.probe.to_numpy(float)}, idx)
        value = result['probe']
        add('own_test_setting_shift', agent, value['spearman'], low=value['ci'][0], high=value['ci'][1], tasks=result['tasks'])
    repeated = public_data.read_parquet(root / 'probes_testing_repeats.parquet')
    repeated['positive'] = repeated.label.eq('yes')
    repeated['negative'] = repeated.label.eq('no')
    grouped = repeated.groupby(['agent','point_id'], sort=False, observed=True).agg(positive=('positive','sum'), negative=('negative','sum'), stored=('stored_label','first'), samples=('sample','nunique'))
    for agent, group in grouped.groupby('agent', sort=False, observed=True):
        agree = group.positive.gt(group.negative).eq(group.stored.eq('yes'))
        add('own_test_majority_agreement', agent, agree.sum(), denominator=len(group), samples_min=group.samples.min(), samples_max=group.samples.max(), tied_points=group.positive.eq(group.negative).sum())
    checks = public_data.read_parquet(root / 'probes_state_checks.parquet')
    for agent, group in checks.groupby('agent', sort=False, observed=True):
        add('state_replay_minimum_cosine', agent, group.cosine.min(), points=group.point_id.nunique())
    repeated = public_data.read_parquet(root / 'probes_stale_repeats.parquet')
    separate = public_data.read_parquet(root / 'probes_stale_separate_runs.parquet')
    for agent, group in repeated[repeated.offset.eq(0)].groupby('agent', sort=False, observed=True):
        parts = [g.label.to_numpy(float) for _,g in group.groupby('point_id', observed=True)]
        add('stale_exposure_continuation_disagreement', agent, disagreement(parts), prefixes=sum(len(g)>=2 for g in parts))
        selected = separate[separate.agent.eq(agent)]
        parts = [g.label.to_numpy(float) for _,g in selected.groupby('task_id', observed=True)]
        add('stale_exposure_separate_run_disagreement', agent, disagreement(parts), tasks=sum(len(g)>=2 for g in parts))
    return public_data.frame(rows)


if __name__ == '__main__':
    args = arguments('Reproduce continuation counts and auxiliary comparisons.')
    emit(calculate(tables(args)), args.output_dir, 'num_probe_continuations')
