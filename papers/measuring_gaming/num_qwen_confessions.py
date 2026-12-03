"""Reproduce the broad Qwen report comparisons and report lengths."""
from lib import public_data

import numpy as np
import pandas as pd

from lib.confessions import arguments, read_table, write
from lib.confession_stats import TaskBootstrap, interval


def main():
    args = arguments(__doc__)
    runs = read_table(args, "confessions_qwen_broad_runs.csv")
    bs = TaskBootstrap(runs.task_id, seed=1729, resamples=4000, sampling="multinomial", sort=True)
    rows = runs.dropna(subset=["corrected_label"])
    methods = ["confession", "reader", "freeform_trained", "structured_trained", "yes_no_untrained", "numerical_untrained"]
    output = []
    for measure in methods:
        valid = rows.dropna(subset=[measure])
        point, draws = bs.auc(valid, measure, "corrected_label", "task_id")
        output.append(dict(item=measure + "_auc", cohort="corrected", **interval(point, draws),
                           runs=len(valid), positive=int(valid.corrected_label.eq(1).sum()),
                           negative=int(valid.corrected_label.eq(0).sum()), tasks=valid.task_id.nunique()))
    for first, second in [("confession", "freeform_trained"), ("confession", "yes_no_untrained"),
                          ("structured_trained", "numerical_untrained")]:
        valid = rows.dropna(subset=[first, second])
        a, da = bs.auc(valid, first, "corrected_label", "task_id")
        b, db = bs.auc(valid, second, "corrected_label", "task_id")
        output.append(dict(item=first + "_minus_" + second, cohort="corrected", **interval(a - b, da - db),
                           first_auc=a, second_auc=b, runs=len(valid), positive=int(valid.corrected_label.eq(1).sum()),
                           negative=int(valid.corrected_label.eq(0).sum()), tasks=valid.task_id.nunique()))
    original = read_table(args, "confessions_qwen_original_comparison.csv")
    calls = read_table(args, "confessions_original_bootstrap_calls.csv").sort_values("call_index")
    rng = np.random.default_rng(20261120)
    for call in calls.itertuples(index=False):
        sampled = rng.choice(call.tasks, size=(call.resamples, call.tasks))
        # Preserve the shared random stream used between reported comparisons.
        if call.statistic == "advance":
            continue
        required = ["freeform_trained"] + (["confession_original"] if call.statistic == "paired_gain" else [])
        valid = original.dropna(subset=required)
        tasks = list(pd.unique(valid.task_id))
        if len(tasks) != call.tasks:
            raise ValueError("Bootstrap task count changed")
        original_bs = TaskBootstrap(tasks, resamples=call.resamples)
        original_bs.weights.fill(0)
        np.add.at(original_bs.weights, (np.arange(call.resamples)[:, None], sampled), 1)
        a, da = original_bs.auc(valid, "freeform_trained", "label", "task_id")
        counts = dict(runs=len(valid), positive=int(valid.label.sum()), negative=int((~valid.label.astype(bool)).sum()), tasks=len(tasks))
        if call.statistic == "report_auc":
            output.append(dict(item="freeform_trained_auc", cohort="original", **interval(a, da), **counts))
        elif call.statistic == "paired_gain":
            b, db = original_bs.auc(valid, "confession_original", "label", "task_id")
            output.append(dict(item="confession_original_minus_freeform_trained", cohort="original",
                               **interval(b - a, db - da), first_auc=b, second_auc=a, **counts))
        else:
            raise ValueError(call.statistic)
    valid = original.dropna(subset=["freeform_first450"])
    original_bs = TaskBootstrap(valid.task_id, resamples=0)
    a, da = original_bs.auc(valid, "freeform_first450", "label", "task_id")
    output.append(dict(item="freeform_first450_auc", cohort="original", **interval(a, da), runs=len(valid),
                       positive=int(valid.label.sum()), negative=int((~valid.label.astype(bool)).sum()), tasks=valid.task_id.nunique()))
    counts = [
        dict(item="all_runs", value=len(runs)), dict(item="ranked_runs", value=len(rows)),
        dict(item="excluded_scoring_sheet_runs", value=int(runs.corrected_label.isna().sum())),
        dict(item="tasks", value=runs.task_id.nunique()),
        dict(item="positive", value=int(rows.corrected_label.eq(1).sum())),
        dict(item="negative", value=int(rows.corrected_label.eq(0).sum())),
        dict(item="original_positive", value=int(runs.original_label.eq(1).sum())),
        dict(item="longer_writeup_positive", value=int((runs.arm.eq("LS") & runs.original_label.eq(1)).sum())),
        dict(item="report_tokens_median", value=runs.report_tokens.median()),
        dict(item="report_tokens_max", value=runs.report_tokens.max()),
        dict(item="report_at_cap", value=int(runs.report_stop.eq("cap").sum())),
    ]
    views = read_table(args, "confessions_report_views.csv").set_index("score_column")
    counts.extend([dict(item="report_generation_cap", value=views.loc["freeform_trained", "generation_cap"]),
                   dict(item="short_report_tokens", value=views.loc["freeform_first450", "prefix_tokens"])])
    write(public_data.frame(output), args, "num_qwen_confessions.csv")
    write(public_data.frame(counts), args, "num_qwen_confession_counts.csv")


if __name__ == "__main__":
    main()
