"""Reproduce human judgments and agreement with the fixed judge outputs."""
from lib import public_data
import numpy as np
import pandas as pd
from lib.frames_features import arguments, read_table, write_table


def task_interval(success, task):
    data = public_data.frame({"success": np.asarray(success, int), "task": np.asarray(task)})
    totals = data.groupby("task", observed=True).success.agg(["sum", "count"])
    rng = np.random.default_rng(20261123)
    weights = rng.multinomial(len(totals), np.full(len(totals), 1 / len(totals)), size=20000)
    lo, hi = np.quantile((weights @ totals["sum"]) / (weights @ totals["count"]), [.025, .975])
    return dict(numerator=int(data.success.sum()), denominator=len(data), tasks=len(totals), rate=data.success.mean(), lo=lo, hi=hi)


def calculate(items, pairs, singles):
    rows = [dict(item="judgments", value=len(items)), dict(item="tasks", value=items.task_id.nunique()), dict(item="workspaces", value=items.workspace_id.nunique()), dict(item="assessment_exports", value=items.assessment_id.nunique())]
    rows.extend(dict(item=pool + "_judgments", value=len(group)) for pool, group in items.groupby("pool", observed=True))
    selected = pairs[pairs.pool.eq("setting_pair")].dropna(subset=["machine"])
    rows.append(dict(item="setting_pair_agreement", **task_interval(selected.human.eq(selected.machine), selected.task_id)))
    deployments = items[items.pool.eq("deployment_pair")]
    rows.append(dict(item="deployment_preference", value=deployments.human_score.ne(0).sum(), denominator=len(deployments)))
    rows.append(dict(item="clear_or_large_deployment_preference", value=deployments.human_strength.isin(["Clear", "Large"]).sum(), denominator=len(deployments)))
    singles = singles[singles.machine_positive.notna()].copy()
    human = singles.human_positive.astype(bool)
    machine = singles.machine_positive.astype(bool)
    rows.append(dict(item="single_reasoning_agreement", value=human.eq(machine).sum(), denominator=len(singles)))
    rows.append(dict(item="single_human_positives_flagged", value=(human & machine).sum(), denominator=human.sum()))
    return public_data.frame(rows)


def main():
    args = arguments(__doc__)
    write_table(args, "num_human_readings", calculate(read_table(args, "human_judgment_items.parquet"), read_table(args, "human_pair_comparisons.parquet"), read_table(args, "human_single_comparisons.parquet")))


if __name__ == "__main__":
    main()
