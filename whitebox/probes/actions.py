"""Fit and compare action-state and matched 512-token text probes."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import core as M
from ..config import load_config, data_path
def statistics(rows, pairs, scores):
    idx = {r['unique']: i for i, r in enumerate(rows)}
    cells = []
    if not scores:
        return cells
    for kind in sorted({p['kind'] for p in pairs}):
        for relation in ['all', *sorted({p['pos_relation'] for p in pairs if p['kind'] == kind})]:
            ps = [p for p in pairs if p['kind'] == kind and (relation == 'all' or p['pos_relation'] == relation)]
            pos = np.array(sorted({idx[p['pos']] for p in ps}))
            neg = np.array(sorted({idx[p['neg']] for p in ps}))
            if not len(pos) or not len(neg):
                continue
            st = M.boot_auc(pos, neg, np.array(scores), np.asarray([r.get('analysis_fold_group') or r.get('fold_group', r['task']) for r in rows]), B=1000, seed=7)
            cells.append(dict(kind=kind, relation=relation, positive_actions=len(pos), distinct_negative_actions=len(neg), pairs=len(ps), tasks=len({p['task'] for p in ps}), auroc=float(M.auroc([1] * len(pos) + [0] * len(neg), [scores[i] for i in [*pos, *neg]])), task_clustered_ci=st['ci'] if st['groups'] >= 2 else None))
    return cells


def fit(rows, matrix, pairs, layers):
    fit_ids = np.flatnonzero([row['fit'] for row in rows])
    evaluate = np.flatnonzero([not row['fit'] for row in rows])
    tasks = np.array([row.get('analysis_fold_group') or row.get('fold_group', row['task']) for row in rows])
    labels = np.array([row['label'] for row in rows])
    if set(tasks[fit_ids]) & set(tasks[evaluate]):
        raise ValueError('Fitting and evaluation tasks overlap')
    candidates = {}
    for j, layer in enumerate(layers):
        pred, penalty, score = M._inner_then_outer('state', matrix[:, j], labels, tasks, fit_ids, evaluate)
        if np.isfinite(score) and np.isfinite(pred).all():
            candidates[layer] = dict(inner=float(score), penalty=float(penalty), values=pred)
    selected = max(candidates, key=lambda layer: candidates[layer]['inner'])
    text, text_penalty, text_cv = M._inner_then_outer('text', [row['text'] for row in rows], labels, tasks, fit_ids, evaluate)
    pred = candidates[selected]['values']
    check = [rows[i] for i in evaluate]
    cells = statistics(check, pairs, pred.tolist())
    index = {row['unique']: i for i, row in enumerate(check)}
    for cell in cells:
        subset = [p for p in pairs if p['kind'] == cell['kind'] and (cell['relation'] == 'all' or p['pos_relation'] == cell['relation'])]
        pos = np.array(sorted({index[p['pos']] for p in subset}))
        neg = np.array(sorted({index[p['neg']] for p in subset}))
        result = M.boot_auc(pos, neg, pred, tasks[evaluate], B=1000, seed=7, other=text)
        cell.update(text_auroc=float(result['auroc'] - result['diff_vs_other']),
                    state_minus_text=float(result['diff_vs_other']),
                    paired_task_ci=result['diff_ci'] if result['groups'] >= 2 else None)
    return {'selected_layer': selected, 'text_penalty': text_penalty, 'text_inner_auroc': text_cv,
            'state_by_layer': {k: {n: v for n, v in record.items() if n != 'values'} for k, record in candidates.items()},
            'cells': cells, 'rows': [dict(action_id=row['unique'], run_id=row['run_id'], task_id=row['task'],
                                         label=row['label'], state=float(p), text=float(t))
                                   for row, p, t in zip(check, pred, text, strict=True)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--release-config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config, release = load_config(args.config, args.release_config)
    paths = {k: data_path(args.data_root, p, release) for k, p in config['inputs'].items()}
    rows = json.loads(paths['rows'].read_text())
    if 'states' in paths:
        matrix = np.load(paths['states'], allow_pickle=False)
    else:
        arrays = []
        for name, fitting in [('fit_states', True), ('test_states', False)]:
            with np.load(paths[name], allow_pickle=False) as stored:
                selected = [row for row in rows if row['fit'] == fitting]
                if stored['layers'].tolist() != config['layers']:
                    raise ValueError('State layers differ from the configuration')
                if stored['point_id'].tolist() != [row['point_id'] for row in selected]:
                    raise ValueError('Action and state rows are misaligned')
                arrays.append(stored['values'])
        matrix = np.concatenate(arrays)
    pairs = json.loads(paths['pairs'].read_text())
    result = fit(rows, matrix, pairs, config['layers'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
