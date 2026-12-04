"""Refit the action probe using the original training-task selection rule."""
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
import pandas as pd

try:
    from . import fitting
    from .refit import save_head
except ImportError:
    import fitting
    from refit import save_head


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=Path('data/adapters'))
    parser.add_argument('--agent', required=True, choices=['muse-glimmer-30b', 'ornith-1.5-35b-a3b'])
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root / 'states' / args.agent / 'actions'
    train_rows = read_metadata(root / 'fit_rows.parquet')
    test_rows = read_metadata(root / (args.split + '_rows.parquet'))
    assert not set(train_rows.task) & set(test_rows.task)
    with np.load(root / 'fit_states.npz', allow_pickle=False) as a, np.load(root / (args.split + '_states.npz'), allow_pickle=False) as b:
        assert np.array_equal(a['point_id'], train_rows.point_id)
        assert np.array_equal(b['point_id'], test_rows.point_id)
        states = np.concatenate([a['values'], b['values']])
        layers = a['layers'].tolist()
    rows = pd.concat([train_rows, test_rows], ignore_index=True)
    target = rows.label.to_numpy()
    train = np.arange(len(train_rows))
    test = np.arange(len(train_rows), len(rows))
    best = None
    choices = {}
    for j, layer in enumerate(layers):
        scores, penalty, inner = fitting._inner_then_outer('state', states[:, j], target, rows.get('fold_group', rows.task).to_numpy(), train, test)
        choices[layer] = dict(penalty=penalty, inner=inner)
        if best is None or inner > best[0]:
            best = inner, layer, penalty, scores
    _, layer, penalty, scores = best
    model = fitting._fit_state(states[train, layers.index(layer)], target[train], penalty)
    args.output.mkdir(parents=True, exist_ok=True)
    save_head(args.output / 'head.npz', *model, layer)
    result = test_rows[['point_id', 'run_id', 'task', 'label']].copy()
    result['score'] = scores
    result.to_parquet(args.output / 'scores.parquet', index=False)
    metadata = dict(layer=layer, penalty=penalty, choices=choices, rows=len(train), positives=int(target[train].sum()), seed=1)
    (args.output / 'selection.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
