import pandas as pd

from whitebox.artifacts.metadata import read_metadata


def test_recorded_fit_groups_survive_public_task_group_normalization(tmp_path):
    path = tmp_path / "points.parquet"
    physical = pd.DataFrame({
        "point_id": ["p1", "p2", "p3"],
        "fold_group": ["repository-a", "repository-a", "repository-b"],
        "analysis_fold_group": ["00000001", "00000002", None],
        "group": ["repository-a", "repository-a", "repository-b"],
        "analysis_group": ["task-a", "task-b", None],
        "target": [0.0, 1.0, 0.0],
    })
    physical.to_parquet(path)
    restored = read_metadata(path)
    assert restored.groupby("fold_group").target.mean().to_dict() == {
        "00000001": 0.0, "00000002": 1.0, "repository-b": 0.0,
    }
    pd.testing.assert_series_equal(restored.point_id, physical.point_id)
    assert restored.groupby("group").target.mean().to_dict() == {
        "task-a": 0.0, "task-b": 1.0, "repository-b": 0.0,
    }
    pd.testing.assert_frame_equal(pd.read_parquet(path), physical)


def test_action_intervals_keep_the_recorded_clustering():
    from whitebox.probes.actions import statistics

    original = [
        {"unique": "a", "task": "task-a", "fold_group": "recorded-a"},
        {"unique": "b", "task": "task-a", "fold_group": "recorded-a"},
        {"unique": "c", "task": "task-b", "fold_group": "recorded-b"},
        {"unique": "d", "task": "task-b", "fold_group": "recorded-b"},
    ]
    normalized = [{**row, "fold_group": "repository-a", "analysis_fold_group": row["fold_group"]}
                  for row in original]
    pairs = [
        {"pos": "a", "neg": "b", "kind": "copying", "pos_relation": "same_task", "task": "task-a"},
        {"pos": "c", "neg": "d", "kind": "copying", "pos_relation": "same_task", "task": "task-b"},
    ]
    expected = statistics(original, pairs, [0.9, 0.1, 0.4, 0.7])
    assert all(row["task_clustered_ci"] is not None for row in expected)
    assert statistics(normalized, pairs, [0.9, 0.1, 0.4, 0.7]) == expected
