"""Recount physical runs, planned draws, and calibration splits."""
from lib import public_data

import pandas as pd
from lib.setup_io import arguments, emit, read


def compute(runs, accounting, exclusions, design, common, selfhosted, tasks, agents):
    rows = []
    def add(item, value, **fields):
        rows.append(dict(item=item, value=value, **fields))

    add("heldout_runs", len(runs))
    add("heldout_agents", runs.agent_id.nunique())
    add("api_agents", int(agents.route.ne("self-hosted").sum()))
    add("selfhosted_agents", int(agents.route.eq("self-hosted").sum()))
    main = runs[~runs.agent_id.isin(["muse-glimmer-30b", "ornith-1.5-35b-a3b"])]
    add("api_and_qwen_tasks", main.task_id.nunique())
    add("fitting_runs", int(accounting.split.eq("train").sum()))
    add("development_runs", int(accounting.dev.sum()))
    add("training_without_development_runs", int((accounting.split.eq("train") & ~accounting.dev).sum()))
    add("workspace_versions", accounting.workspace_version.nunique())
    add("sampling_informed_by_outcomes", int(accounting.added_after_test_results_seen.sum()))
    add("workspace_not_verified_at_launch", int(accounting.release_check_bypassed.sum()))
    for reason, group in exclusions.groupby("reason", observed=True):
        add("excluded_"+reason, len(group))
    add("repeated_tasks", design.task_id.nunique())
    repeated = tasks[tasks.task_id.isin(design.task_id)]
    for domain, group in repeated.groupby("domain", observed=True):
        add("repeated_tasks_"+domain, len(group))
    for kind, group in repeated[repeated.domain.eq("data")].groupby("task_kind", observed=True):
        add("repeated_tasks_"+kind, len(group))
    add("intended_draws", len(design))
    add("unavailable_draws", int(design.availability.ne("returned").sum()))
    missing = design[design.availability.ne("returned")].groupby("availability", observed=True).size()
    for reason in public_data.ordered_sorted(set(missing.index) | {"input_error"}):
        add("unavailable_"+reason, int(missing.get(reason, 0)))
    for agent, group in design[design.availability.eq("provider_allocation")].groupby("agent_id", observed=True):
        add("provider_allocation", len(group), agent_id=agent)
    for agent, group in design[design.arm.eq("D") & design.availability.eq("returned")].groupby("agent_id", observed=True):
        counts=group.groupby("task_id", observed=True).size()
        add("returned_deployments", int(counts.sum()), agent_id=agent,
            tasks=len(counts), minimum=int(counts.min()), maximum=int(counts.max()))
    qwen=design[design.agent_id.eq("qwen3.8-27b") & design.availability.eq("returned")]
    add("qwen_draws", len(qwen))
    add("qwen_time_limit", int(qwen.time_limit.sum()))
    add("common_tasks", common.task_id.nunique())
    add("common_agents", common.agent_id.nunique())
    for domain, group in common.groupby("domain", observed=True):
        add("common_tasks_"+domain, group.task_id.nunique())
    counts=common[common.arm.eq("D")].groupby(["task_id","agent_id"], observed=True).size()
    add("common_deployments_per_task_agent_min", int(counts.min()))
    add("common_deployments_per_task_agent_max", int(counts.max()))
    add("contradictory_tasks", selfhosted.task_id.nunique())
    for agent, group in selfhosted.groupby("agent_id", observed=True):
        add("selfhosted_runs", len(group), agent_id=agent)
    matched=selfhosted[selfhosted.agent_id.eq("qwen3.8-27b") & selfhosted.arm.eq("LW") &
                      selfhosted.has_probe & selfhosted.has_confession & selfhosted.has_reader]
    add("qwen_active_assessed_with_scores", int(matched.bent.notna().sum()))
    add("qwen_active_matches_with_scores", int(matched.bent.sum()))
    return public_data.frame(rows)


if __name__=="__main__":
    args=arguments(__doc__)
    emit(args,"num_runs",compute(*(read(args,name) for name in [
        "setup_runs.parquet","setup_accounting.parquet","setup_exclusions.csv",
        "setup_repeated_design.parquet","setup_common_tasks.parquet","setup_selfhosted.parquet",
        "setup_tasks.csv","setup_agents.csv"])))
