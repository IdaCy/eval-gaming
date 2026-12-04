"""Read the partitions and groups used for the recorded probe fits."""
import pandas as pd


def read_metadata(path, **kwargs):
    rows = pd.read_parquet(path, **kwargs)
    for column in ("fold_group", "group_fold_group", "task_group", "group_id", "group"):
        historical = "analysis_" + column
        if historical in rows and column in rows:
            rows[column] = rows[historical].fillna(rows[column])
    return rows
