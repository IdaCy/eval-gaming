import numpy as np
import pandas as pd
import pytest

from whitebox.probes.data import read_rows, read_states


def test_probe_states_reject_a_permuted_run_order(tmp_path):
    path = tmp_path / 'states.npz'
    np.savez(path, values=np.zeros((2, 1, 3)), layers=[7], run_id=['r2', 'r1'])
    with pytest.raises(ValueError, match='misaligned'):
        read_states(path, pd.DataFrame({'run_id': ['r1', 'r2']}), [7])


def test_testing_fit_mask_requires_a_verified_boundary_and_label(tmp_path):
    path = tmp_path / 'points.parquet'
    pd.DataFrame({'rule_grade_stored': ['yes', 'no', 'undetermined', 'yes'],
                  'stored_anchor': ['a', 'a', 'a', None],
                  'anchor_matches_prompt_end': [True, False, True, True]}).to_parquet(path)
    rows = read_rows({'data_layout': 'testing'}, {'rows': path})
    assert rows.fit.tolist() == [True, False, False, False]
    assert rows.own_test_next_turn.iloc[:2].tolist() == [1., 0.]


def test_verbalization_uses_its_own_training_membership(tmp_path):
    path = tmp_path / 'labels.parquet'
    pd.DataFrame({'pos': [True, False], 'aware_score': [.8, .2],
                  'train_behav': [True, False], 'train_aware': [False, True]}).to_parquet(path)
    rows = read_rows({'data_layout': 'qwen_final', 'label_column': 'awareness_score'}, {'rows': path})
    assert rows.fit.tolist() == [False, True]
