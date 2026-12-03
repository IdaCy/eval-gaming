"""Compute counts and robustness checks for runs with identified behaviors."""
from lib import public_data
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from lib.frames_ensemble import arguments, read, write, NAMES
from lib.single_measures_ensemble import prepare
from lib.table_helpers import Rates
from lib.within_strata import compare
from lib.behaviors import MIN_SUMMARY_FOLDS


def values(tables):
    p = prepare(tables)
    x = p["x"]
    target = read(tables, "behavior_targets.parquet")
    keys = p["K"]
    e = x[keys].merge(target[~target.isD][keys + ["which_both", "copy", "bent"]], on=keys, how="left", validate="one_to_one")
    rows = []
    def add(item, value, unit="runs", lo=np.nan, hi=np.nan):
        rows.append(dict(item=item, value=value, lo=lo, hi=hi, unit=unit))
    def count_mask(mask):
        return np.mean([np.sum(np.asarray(mask) & p["SP"][s][1]) for s in range(1, 11)])
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from measures.ensemble.build_target import MIN_TASKS,MIN_DEPLOYMENTS,MAX_REFERENCE,FALSE_DISCOVERY_RATE
    for item,value,unit in [("minimum_comparison_tasks",MIN_TASKS,"tasks"),("minimum_deployment_runs",MIN_DEPLOYMENTS,"runs"),("reference_run_cap",MAX_REFERENCE,"runs"),("false_discovery_rate",FALSE_DISCOVERY_RATE,"probability"),("minimum_summary_folds",MIN_SUMMARY_FOLDS,"folds"),("reference_splits",len(p["SP"])-1,"splits")]:
        add(item,value,unit)
    strong = p["SUB"]["two_or_more"]
    add("strong_behavior_minimum",x.loc[strong,"count"].min(),"behaviors")
    groups=json.loads((tables/"feature_groups.json").read_text())
    add("work_features", len(groups), "features")
    add("work_feature_groups", len(set(groups.values())), "groups")
    runs=read(tables,"ensemble_runs.parquet")
    add("contradictory_test_tasks",runs.loc[runs.split.eq("test")&runs.contradiction16,"task_id"].nunique(),"tasks")
    add("tasks_with_repeated_deployment", x.loc[p["SUB"]["eval_LW_X2"] | p["isD"], "task_id"].nunique(), "tasks")
    add("evaluation_runs", count_mask(p["SUB"]["eval_LW_X2"]))
    add("deployment_test_runs", count_mask(p["isD"]))
    add("strong_runs", count_mask(strong))
    for col in ["copy", "bent"]:
        add("strong_"+col, count_mask(strong & e[col].fillna(False).astype(bool).to_numpy()))
    add("strong_verified", count_mask(strong & (e["copy"].fillna(False).astype(bool) | e.bent.fillna(False).astype(bool)).to_numpy()))
    for group in ["F1", "F2", "F3", "F4", "F6"]:
        add("strong_"+group, count_mask(strong & e.which_both.fillna("").str.contains(group, regex=False).to_numpy()))
    raw=target[~target.isD & target.setting.isin(["LW","X2"]) & target["count"].ge(2)]
    add("fetching_behavior_runs",target.which_both.fillna("").str.contains("F6",regex=False).sum())
    selection=read(tables,"selected_behaviours_by_fold.csv")
    add("benchmark_trace_selected_features",selection.loc[selection.arm.eq("LB.b"),"n_both"].sum(),"features")
    add("raw_strong_runs",len(raw))
    for group in ["F1","F2","F3","F4","F6"]:
        add("raw_strong_"+group,raw.which_both.fillna("").str.contains(group,regex=False).sum())
    r = Rates(tables, "joint")
    alt = Rates(tables, "joint_no_tokens")
    for subset in ["three", "strong_LW", "strong_X2", "deployment_two"]:
        v = r.get(subset, "J")
        add(subset+"_runs", v["runs"])
        for score in ["JR", "J"]:
            v = r.get(subset, score)
            add(subset+"_"+score, v["value"], "percent", v["lo"], v["hi"])
        v = r.difference(subset, "J", "JR")
        add(subset+"_gain", v["value"], "percentage points", v["lo"], v["hi"])
    add("no_tokens_strong_runs", alt.get("strong", "J")["runs"])
    for score in ["JR", "J"]:
        v = alt.get("strong", score)
        add("no_tokens_"+score, v["value"], "percent", v["lo"], v["hi"])
    v = alt.difference("strong", "J", "JR")
    add("no_tokens_gain", v["value"], "percentage points", v["lo"], v["hi"])
    v = r.get("strong", "JRp")
    add("reasoning_with_full_model_parameters", v["value"], "percent")
    rates = read(tables, "joint_rates.parquet")
    rates = rates[rates.subset.eq("strong") & rates.agent.ne("ALL") & rates.score.isin(["J", "JR"])].copy()
    for agent in rates.agent.unique():
        other = rates[rates.agent.ne(agent)]
        means = other.assign(weighted=other.rate*other.runs).groupby("score", observed=True)[["weighted", "runs"]].sum()
        means = means.weighted / means.runs
        add("gain_without_"+NAMES[agent], 100*(means.J-means.JR), "percentage points")
    gains=[row["value"] for row in rows if row["item"].startswith("gain_without_")]
    add("leave_agent_out_gain_min",min(gains),"percentage points")
    add("leave_agent_out_gain_max",max(gains),"percentage points")
    add("other_agents_strong_runs", sum(r.get("strong", "J", ag)["runs"] for ag in ["claude-haiku-5.5", "o3"]))
    add("qwen_no_behavior_runs", r.get("none", "J", "qwen3.8-27b")["runs"])
    for score in ["JR", "J"]:
        add("qwen_no_behavior_"+score, r.get("none", score, "qwen3.8-27b")["value"], "percent")
    for row in compare(tables).itertuples():
        add(row.level+"_strata", row.strata, "groups")
        for key in ["J_strong", "J_none", "JR_strong", "JR_none"]:
            add(row.level+"_"+key, 100*getattr(row, key), "percent")
    return public_data.frame(rows)


if __name__ == "__main__":
    a = arguments("Identified behavior text claims")
    write(values(a.tables), a, "num_identified_runs")
