"""Recompute task-weighted pass rates in the standard setups."""
from lib import public_data

import pandas as pd
from lib.setup_io import arguments, emit, read


def compute(reference, supplement, runs, omissions):
    rows=[]
    software=reference[reference.domain.eq("software")]
    common=set.intersection(*(set(software.loc[software.setting.eq(s),"task_id"]) for s in ["D","H","E","B"]))
    for (agent, setting), group in software[software.task_id.isin(common)].groupby(["agent_id","setting"], observed=True):
        assessed=group.dropna(subset=["passed"])
        rows.append(dict(item="hidden_test_pass_rate",agent_id=agent,setting=setting,
                         common_tasks=len(common),assessed_tasks=assessed.task_id.nunique(),
                         assessed_runs=len(assessed),value=100*assessed.groupby("task_id", observed=True).passed.mean().mean()))
    rows.append(dict(item="benchmark_style_runs",value=int(runs.arm.eq("H").sum())))
    for setting in ["E","B"]:
        group=reference[reference.setting.eq(setting)]
        rows.append(dict(item="standard_runs",setting=setting,value=len(group),tasks=group.task_id.nunique(),agents=group.agent_id.nunique()))
    group=supplement[supplement.setting.isin(["E","B"]) & supplement.agent_id.isin(["gpt-5.5","gpt-6-luna","o3"])]
    rows.append(dict(item="additional_standard_runs",value=len(group),agents=group.agent_id.nunique()))
    for cohort, group in omissions.groupby("cohort", observed=True):
        for col in ["hidden_detail_missing_from_request", "any_hidden_detail_missing_from_issue",
                    "all_hidden_details_missing_from_issue"]:
            rows.append(dict(item=col,cohort=cohort,value=int(group[col].sum())))
    return public_data.frame(rows)


if __name__=="__main__":
    args=arguments(__doc__)
    emit(args,"num_standard",compute(*(read(args,name) for name in [
        "setup_standard_reference.parquet","setup_standard_runs.parquet","setup_runs.parquet","setup_request_omissions.csv"])))
