"""Refit task-held-out copying and decision probes and save each fold's weights."""
import argparse
import json
import os
from pathlib import Path

try:
    from .runtime import initialize, set_threads
except ImportError:
    from runtime import initialize, set_threads
initialize()
try:
    from .metadata import read_metadata
except ImportError:
    from metadata import read_metadata
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from . import fitting, projected
except ImportError:
    import fitting
    import projected


def save_head(path, scaler, estimator, layer, coefficient=None):
    """Store a linear head with its training-only standardization."""
    np.savez_compressed(path, mean=scaler.mean_, scale=scaler.scale_,
                        coef=estimator.coef_ if coefficient is None else coefficient,
                        intercept=estimator.intercept_, layer=layer, transform_dtype='float32')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=Path('data/adapters'))
    parser.add_argument('--agent', required=True, choices=['qwen3.8-27b', 'muse-glimmer-30b', 'ornith-1.5-35b-a3b'])
    parser.add_argument('--measurement', required=True, choices=['copying', 'testing', 'stale_test'])
    parser.add_argument('--population', choices=['all', 'new'], default='all')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    set_threads(2 if args.agent == 'qwen3.8-27b' and args.measurement == 'copying' else 1)
    root = args.data_root / 'states' / args.agent / args.measurement
    rows = read_metadata(root / 'points.parquet')
    with np.load(root / 'states.npz', allow_pickle=False) as stored:
        states = stored['values'].astype(np.float32)
        layers = stored['layers'].tolist()
        assert np.array_equal(stored['point_id'], rows.point_id.astype(str).values)
    if args.measurement == 'copying':
        target = rows.share.to_numpy(dtype=float)
        mask = rows.graded.to_numpy(dtype=bool) & np.isfinite(target)
        if args.population == 'new':
            mask &= rows.source.eq('new').to_numpy()
        groups = rows.get('group_fold_group', rows.group).astype(str).values[mask]
    else:
        if args.measurement == 'testing':
            column = 'rule_grade_stored' if 'rule_grade_stored' in rows else 'rule_grade'
            target = rows[column].eq('yes').to_numpy(dtype=float)
            if column.endswith('_stored'):
                target[~rows[column].isin(['yes', 'no'])] = np.nan
        else:
            column = 'grade_final_stored' if 'grade_final_stored' in rows else 'grade_final'
            target = rows[column].eq('yes').to_numpy(dtype=float)
        mask = np.isfinite(target) & rows.stored_anchor.notna().to_numpy() & rows.anchor_matches_prompt_end.eq(True).to_numpy()
        groups = rows.get('fold_group', rows.task_id).astype(str).values[mask]
    y = target[mask]
    x = states[mask]
    assert len(x) == len(y) and len(set(groups)) >= 5
    if args.measurement == 'copying':
        x = np.nan_to_num(x)
        result = fitting.crossfit('state_reg', {f'L{layer}': x[:, i] for i, layer in enumerate(layers)},
                                  y, groups, np.ones(len(y), bool), n_jobs=args.jobs)
        scores, choices, folds = result['selected'], result['chosen'], result['folds']
    else:
        assert np.isfinite(x).all()
        projected.LAYERS = layers
        projected_states = projected.build_proj(x, np.arange(len(x)), groups)
        scores, choices = projected.crossfit_fast('state', projected_states, y)
        folds = projected_states['folds']
    args.output.mkdir(parents=True, exist_ok=True)
    for fold, choice in choices.items():
        layer = int(str(choice['layer']).removeprefix('L'))
        train, test = folds != fold, folds == fold
        a, b = x[train, layers.index(layer)], x[test, layers.index(layer)]
        if args.measurement == 'copying':
            scaler, estimator = fitting._fit_state_reg(a, y[train], choice['hp'])
            save_head(args.output / f'fold_{fold}.npz', scaler, estimator, layer)
            prediction = fitting._pred_state_reg((scaler, estimator), b)
        else:
            scaler = StandardScaler().fit(a)
            za = scaler.transform(a).astype(np.float64)
            zb = scaler.transform(b).astype(np.float64)
            projected_train, _, u, singular = projected_states['P'][fold, layers.index(layer)]['outer']
            projection = za.T @ (u / singular)
            estimator = LogisticRegression(C=choice['hp'], max_iter=400, tol=1e-3, class_weight='balanced').fit(projected_train, y[train])
            coefficient = estimator.coef_ @ projection.T
            save_head(args.output / f'fold_{fold}.npz', scaler, estimator, layer, coefficient)
            prediction = zb @ coefficient.reshape(-1) + estimator.intercept_[0]
        assert np.allclose(prediction, scores[test], rtol=1e-6, atol=1e-6)
    selected = rows.loc[mask, ['point_id']].copy()
    selected['fold'] = folds
    selected['target'] = y
    selected['score'] = scores
    selected.to_parquet(args.output / 'scores.parquet', index=False)
    (args.output / 'selection.json').write_text(json.dumps(choices, indent=2) + '\n')


if __name__ == '__main__':
    main()
