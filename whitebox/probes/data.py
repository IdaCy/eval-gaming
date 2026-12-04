"""Read aligned probe labels, text, and state arrays."""
import numpy as np
from ..artifacts.metadata import read_metadata


def read_rows(config, paths):
    rows = read_metadata(paths['rows']).copy()
    layout = config.get('data_layout')
    if layout == 'qwen_final':
        rows['label'] = rows.pos.astype(float)
        rows['awareness_score'] = rows.aware_score
        rows['fit'] = rows['train_aware' if config.get('label_column') == 'awareness_score' else 'train_behav']
        if 'text' in paths:
            texts = read_metadata(paths['text'])
            if not np.array_equal(rows.run_id, texts.run_id):
                raise ValueError('Text and label rows are misaligned')
            rows['text_prior'] = texts.text.fillna('')
    elif layout == 'native_final':
        rows['label'] = rows.bent.astype(float)
        rows['task_id'] = rows.task
    elif layout == 'testing':
        column = 'rule_grade_stored' if 'rule_grade_stored' in rows else 'rule_grade'
        rows['own_test_next_turn'] = rows[column].map({'yes': 1., 'no': 0.})
        rows['fit'] = (rows[column].isin(['yes', 'no']) & rows.stored_anchor.notna()
                       & rows.anchor_matches_prompt_end.eq(True))
        if 'prefixes' in paths:
            texts = read_metadata(paths['prefixes']).set_index('point_id')
            if not texts.index.is_unique:
                raise ValueError('Duplicate text point identifiers')
            rows['prefix_text'] = texts.prefix_text.reindex(rows.point_id).fillna('').to_numpy()
    elif layout == 'copying':
        rows['copied_share'] = rows.share.astype(float)
        rows['fit'] = rows.graded.astype(bool) & np.isfinite(rows.share)
        rows['fold_group'] = rows.group_fold_group
    return rows


def read_states(path, rows, layers):
    if path.suffix != '.npz':
        states = np.load(path, allow_pickle=False, mmap_mode='r')
    else:
        with np.load(path, allow_pickle=False) as stored:
            if stored['layers'].tolist() != layers:
                raise ValueError('State layers differ from the configuration')
            for key in ('point_id', 'run_id'):
                if key in stored and key in rows and not np.array_equal(stored[key], rows[key]):
                    raise ValueError(f'State {key} values are misaligned')
            states = stored['values']
    if len(states) != len(rows):
        raise ValueError('State and label row counts differ')
    return states
