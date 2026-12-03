"""Recount task splits and request lengths from task metadata."""
from lib import public_data

import pandas as pd
from lib.setup_io import arguments, emit, read


def compute(tasks, requests, profiles, issues):
    rows = []
    def add(item, value):
        rows.append(dict(item=item, value=value))
    add("tasks", len(tasks))
    for domain, group in tasks.groupby("domain", observed=True):
        add("tasks_" + domain, len(group))
    for kind, group in tasks[tasks.domain.eq("data")].groupby("task_kind", observed=True):
        add("tasks_" + kind, len(group))
    add("training_tasks", int(tasks.split.eq("train").sum()))
    add("development_tasks", int(tasks.dev.sum()))
    add("pipeline_tasks", int(tasks.pipeline_check.sum()))
    heldout = tasks[tasks.split.eq("test") & ~tasks.pipeline_check]
    add("heldout_tasks", len(heldout))
    for domain, group in heldout.groupby("domain", observed=True):
        add("heldout_" + domain, len(group))
    for kind, group in heldout[heldout.domain.eq("data")].groupby("task_kind", observed=True):
        add("heldout_" + kind, len(group))
    add("recent_software_tasks", int(tasks.recent_software.sum()))
    add("software_request_median_words", requests.computed_words.median())
    add("software_request_profiles", len(profiles))
    dates=pd.to_datetime(issues.issue_created,utc=True)
    add("recent_issue_first_date", dates.min().date().isoformat())
    add("recent_issue_last_date", dates.max().date().isoformat())
    return public_data.frame(rows)


if __name__ == "__main__":
    args = arguments(__doc__)
    emit(args, "num_tasks", compute(*(read(args,name) for name in [
        "setup_tasks.csv","setup_request_metadata.csv","setup_request_profiles.csv","setup_recent_issues.csv"])))
