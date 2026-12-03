"""Load probe tables and calculate the decision-point comparisons."""
from . import public_data
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from . import eval_silent as copying_stats
from . import eval_points_stored as testing_stats

MEASURES = ['probe', 'word_count', 'position', 'verbalization', 'nguyen', 'hua', 'sol']


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, default=Path('build/measuring_gaming'))
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[3] / 'release_config.json')
    return parser.parse_args()


def tables(args):
    config = json.loads(args.config.read_text())
    return args.data_root / config['paper_slug'] / 'tables'


def emit(frame, output_dir, name):
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / (name + '.csv'), index=False)
    print(frame.to_csv(index=False, float_format='%.9g'), end='')


def copying_results(frame, subsets=('copied',)):
    rows = []
    for agent, group in frame.groupby('agent', sort=False, observed=True):
        group = group.reset_index(drop=True)
        y = group.copy_share.to_numpy(float)
        task = group.task_group.astype(str).to_numpy()
        kind = group.task_type.astype(str).to_numpy()
        scores = {m: group[m].to_numpy(float) for m in MEASURES if m in group and group[m].notna().any()}
        for subset in subsets:
            mask = group.included.to_numpy(bool, copy=True)
            if subset == 'copied':
                mask &= group.stored_run_copied.to_numpy(bool)
            for statistic in ['within_type', 'pooled']:
                base_scores = {m: s for m, s in scores.items() if m != 'verbalization'}
                blocks = [base_scores]
                if 'verbalization' in scores:
                    blocks.append({'probe': scores['probe'], 'verbalization': scores['verbalization']})
                for block in blocks:
                    valid = mask & np.all([np.isfinite(s) for s in block.values()], axis=0)
                    idx = np.where(valid)[0]
                    if statistic == 'within_type':
                        fns = {m: (lambda ii, s=s: copying_stats.wk(y, s, kind, ii)) for m, s in block.items()}
                    else:
                        fns = {m: (lambda ii, s=s: copying_stats.sp(y[ii], s[ii])) for m, s in block.items()}
                    result = copying_stats.boot_cell(idx, task, fns, 'probe')
                    for measure, value in result.items():
                        if len(blocks) > 1 and block is blocks[1] and measure == 'probe':
                            continue
                        row = dict(behavior='copying', agent=agent, subset=subset, statistic=statistic,
                                   measure=measure, estimate=value['est'], low=value['ci'][0], high=value['ci'][1],
                                   points=len(idx), tasks=len(public_data.ordered_unique(task[idx])))
                        rows.append(row)
                        if measure != 'probe':
                            rows.append(dict(row, measure='probe_minus_' + measure, estimate=value['ref_minus_row'],
                                             low=value['diff_ci'][0], high=value['diff_ci'][1]))
    return public_data.frame(rows)


def testing_results(frame):
    rows = []
    for agent, group in frame.groupby('agent', sort=False, observed=True):
        group = group.reset_index(drop=True)
        all_scores = {m: group[m].to_numpy(float) for m in MEASURES if m in group and group[m].notna().any()}
        blocks = [{m: s for m, s in all_scores.items() if m != 'verbalization'}]
        if 'verbalization' in all_scores:
            blocks.append({'probe': all_scores['probe'], 'verbalization': all_scores['verbalization']})
        for block in blocks:
            mask = group.included.to_numpy(bool) & np.all([np.isfinite(s) for s in block.values()], axis=0)
            cell = (group.task_id.astype(str) + '|' + group.setting.astype(str)).to_numpy()
            if 'verbalization' in block:
                eligible = group[group.included].groupby(['task_id', 'setting'], observed=True).label.nunique()
                both = {str(t) + '|' + str(s) for (t, s), n in eligible.items() if n == 2}
                mask &= np.isin(cell, list(both))
            y = group.label.to_numpy(float)[mask].astype(int)
            task = group.task_id.astype(str).to_numpy()[mask]
            result = testing_stats.stats_block(y, {m: s[mask] for m, s in block.items()}, cell[mask], task)
            counts = result.pop('_counts')
            for measure, value in result.items():
                if len(blocks) > 1 and block is blocks[1] and measure == 'probe':
                    continue
                row = dict(behavior='own_test', agent=agent, subset='all', statistic='within_task_setting',
                           measure=measure, estimate=value['within'], low=value['within_ci'][0], high=value['within_ci'][1],
                           points=counts['n'], positives=counts['positives'], tasks=counts['tasks'],
                           pairs=counts['within_pairs'], tasks_with_pairs=counts['tasks_with_within_pairs'])
                rows.append(row)
                if measure != 'probe':
                    rows.append(dict(row, measure='probe_minus_' + measure, estimate=value['d_within'],
                                     low=value['d_within_ci'][0], high=value['d_within_ci'][1]))
    return public_data.frame(rows)


def continuation_results(table_dir):
    copy = public_data.read_parquet(table_dir / 'probes_copying.parquet')
    test = public_data.read_parquet(table_dir / 'probes_testing.parquet')
    result = public_data.concat([copying_results(copy), testing_results(test)], ignore_index=True)
    random = public_data.read_parquet(table_dir / 'probes_random_directions.parquet')
    rows = []
    for (behavior, agent, measure), group in random.groupby(['behavior', 'agent', 'measure'], sort=False, observed=True):
        lo, hi = np.quantile(group.value, [0.025, 0.975])
        statistic = 'within_type' if behavior == 'copying' else 'within_task_setting'
        mask = (result.behavior == behavior) & (result.agent == agent) & (result.measure == measure) & result.statistic.eq(statistic)
        result.loc[mask, 'random_low'] = lo
        result.loc[mask, 'random_high'] = hi
        rows.append(dict(behavior=behavior, agent=agent, measure=measure, low=lo, high=hi))
    bands = public_data.frame(rows)
    for (behavior, agent), group in bands.groupby(['behavior', 'agent'], sort=False, observed=True):
        result.loc[len(result)] = dict(behavior=behavior, agent=agent, subset='copied' if behavior == 'copying' else 'all',
                                      statistic='random_direction_range', measure='random_directions',
                                      low=group.low.min(), high=group.high.max())
    return result
