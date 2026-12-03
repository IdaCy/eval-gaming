"""Fit or apply a probe using released rows, states, and experiment settings."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import core
from .fit import cv
from ..config import load_config, data_path
from .data import read_rows, read_states


def features(rows, config, paths):
    kind = config['kind']
    if kind == 'position':
        if config['selection'] == 'identity':
            return {'position': rows[config['score_column']].to_numpy(dtype=float)}
        tokens = rows['n_prompt'].fillna(rows.prompt_tokens) if 'n_prompt' in rows else rows.prompt_tokens
        return {'position': np.column_stack([rows.turn.to_numpy(dtype=float), np.log(tokens.to_numpy(dtype=float))])}
    if kind in ('texth', 'texth_reg'):
        column = config.get('text_column', 'text_same')
        return {column: core.hashed_counts(rows[column].fillna('').tolist()).tocsr()}
    out = {}
    for family in config.get('families', ['final']):
        x = read_states(paths[family], rows, config['layers'])
        for j, layer in enumerate(config['layers']):
            out[f'{family}|L{layer}'] = np.nan_to_num(np.asarray(x[:, j], dtype=np.float32))
    return out


def fit(rows, Z, config, jobs=1):
    groups = rows['fold_group' if 'fold_group' in rows else config.get('task_column', 'task_id')].astype(str).tolist()
    y = rows[config.get('label_column', 'label')].to_numpy(dtype=float)
    train = rows[config.get('fit_column', 'fit')].to_numpy(dtype=bool)
    if config.get('label_threshold') is not None:
        valid = np.isfinite(y)
        y = (y >= config['label_threshold']).astype(float)
        train &= valid
    if 'calibration_task' in rows and np.any(train & rows.calibration_task.to_numpy(bool)):
        raise ValueError('Calibration tasks cannot be used for fitting')
    if any(len(v) != len(rows) for v in Z.values() if isinstance(v, list)):
        raise ValueError('Rows and features are misaligned')
    kind = config['kind']
    if kind == 'position':
        if config['selection'] == 'identity':
            return Z['position'], None, {'feature': config['score_column']}
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        index = np.flatnonzero(train & np.isfinite(y))
        folds = core.group_folds([groups[i] for i in index], 5, 0)
        scores = np.full(len(y), np.nan)
        for fold in np.unique(folds):
            a, b = index[folds != fold], index[folds == fold]
            scale = StandardScaler().fit(Z['position'][a])
            head = LogisticRegression(max_iter=2000, class_weight='balanced').fit(scale.transform(Z['position'][a]), y[a])
            scores[b] = head.decision_function(scale.transform(Z['position'][b]))
        return scores, None, {'feature': 'turn and log prompt tokens', 'folds': folds.tolist(), 'rows': index.tolist()}
    if config['selection'] == 'projected_nested':
        from .decision import build_proj, crossfit_fast
        index = np.flatnonzero(train & np.isfinite(y))
        states = np.stack(list(Z.values()), axis=1)
        projection = build_proj(states[index], np.arange(len(index)), [groups[i] for i in index], config['layers'])
        selected, chosen = crossfit_fast(kind, projection, y[index])
        scores = np.full(len(y), np.nan)
        scores[index] = selected
        return scores, None, {'chosen': chosen, 'folds': projection['folds'].tolist()}
    if config['selection'] == 'nested':
        index = np.flatnonzero(train & np.isfinite(y))
        local = {name: core._take(values, index) for name, values in Z.items()}
        result = core.crossfit(kind, local, y[index], [groups[i] for i in index], np.ones(len(index), bool), k=5, seed=0, n_jobs=jobs)
        scores = np.full(len(y), np.nan)
        scores[index] = result['selected']
        return scores, None, {'chosen': result['chosen'], 'folds': result['folds'].tolist(), 'rows': index.tolist()}
    index = np.flatnonzero(train)
    if config['selection'] == 'frozen':
        name, hp = config['selected_feature'], config['hp']
        folds = core.group_folds([groups[i] for i in index], 5, 0)
        fitter, predict, _, _ = core.KINDS[kind]
        scores = np.full(len(index), np.nan)
        for fold in np.unique(folds):
            a, b = index[folds != fold], index[folds == fold]
            scores[folds == fold] = predict(fitter(core._take(Z[name], a), y[a], hp), core._take(Z[name], b))
        auc = core.auroc(y[index], scores)
        oof = {(name, hp): scores}
    else:
        (auc, name, hp), oof = cv(kind, Z, y, groups, index, seed=0)
    if name is None:
        raise ValueError('No candidate has a finite validation score')
    fitter, predict, _, _ = core.KINDS[kind]
    head = fitter(core._take(Z[name], index), y[index], hp)
    scores = predict(head, Z[name]).astype(float)
    scores[index] = oof[name, hp]
    metadata = dict(kind=kind, feature=name, hp=hp, train_cv_auroc=auc,
                    fit_rows=len(index), positives=int(y[index].sum()), tasks=len(set(groups[i] for i in index)))
    return scores, dict(model=head, **metadata), metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--release-config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--head', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    config, release = load_config(args.config, args.release_config)
    paths = {k: data_path(args.data_root, v, release) for k, v in config['inputs'].items()}
    rows = read_rows(config, paths)
    Z = features(rows, config, paths)
    if args.head:
        saved = joblib.load(args.head)
        scores = core.KINDS[saved['kind']][1](saved['model'], Z[saved['feature']])
        head, metadata = None, {k: v for k, v in saved.items() if k != 'model'}
    else:
        scores, head, metadata = fit(rows, Z, config, args.jobs)
    args.output.mkdir(parents=True, exist_ok=True)
    columns = [c for c in ('run_id', 'point_id', 'task_id', 'agent_id', 'split', 'fit', 'label') if c in rows]
    result = rows[columns].copy()
    result['score'] = scores
    if 'threshold' in config:
        result['call'] = np.asarray(scores) > config['threshold']
    result.to_parquet(args.output / 'scores.parquet', index=False)
    (args.output / 'selection.json').write_text(json.dumps(metadata, indent=2, default=float) + '\n')
    if head:
        joblib.dump(head, args.output / 'head.joblib')


if __name__ == '__main__':
    main()
