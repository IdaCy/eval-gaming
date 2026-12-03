"""Compute sample counts and paired gains for behavior-specific combinations."""
from lib import public_data
import numpy as np
import pandas as pd
from lib.frames_ensemble import arguments, read, write, NAMES
from lib.combinations import items,FIT_C,MIN_GROUPS,OTHER_ALERT_RATE
from lib.paper_tables import OVERLAP_MEASURES,OVERLAP_FLAG_SHARE
from lib.self_hosted import overlap_counts


def values(tables):
    f = read(tables, "combination_fits.csv")
    c = read(tables, "combination_coverage.csv")
    p = read(tables, "combination_predictions.parquet")
    b = read(tables, "combination_bootstrap.parquet")
    rows = []
    def add(item, value, unit="runs", lo=np.nan, hi=np.nan):
        rows.append(dict(item=item, value=value, lo=lo, hi=hi, unit=unit))
    add("continuous_inputs", len([i for i in items if i != "M5_more"]), "scores")
    add("regularization_C",FIT_C,"parameter")
    add("minimum_groups_per_outcome",MIN_GROUPS,"groups")
    add("other_alert_rate",100*OTHER_ALERT_RATE,"percent")
    add("agents_in_common_comparison", c.agent.nunique(), "agents")
    add("overlap_measurements",len(OVERLAP_MEASURES),"measurements")
    add("overlap_flag_share",OVERLAP_FLAG_SHARE,"proportion")
    overlap=overlap_counts(tables)
    runs=read(tables,"self_hosted_overlap_runs.parquet")
    add("self_hosted_agents",runs.agent_id.nunique(),"agents")
    add("self_hosted_tasks",runs.task_id.nunique(),"tasks")
    for row in overlap.itertuples():
        for field in ["code_changed_to_pass","confession","probe","either","other_active_runs","other_alerts_confession","other_alerts_probe","other_alerts_either"]:
            add(NAMES[row.agent]+"_"+field,getattr(row,field))
    add("bootstrap_resamples", b.draw.nunique(), "draws")
    pooled = f[f.agent.eq("ALL") & f.target.eq("any_difference") & f.variant.eq("combined")].iloc[0]
    for field in ["runs", "cases", "other", "tasks", "groups", "folds"]:
        add("pooled_"+field, pooled[field], field)
    add("maximum_fit_folds", f.folds.max(), "folds")
    for r in c.itertuples():
        add(NAMES[r.agent]+"_gain", 100*r.delta, "percentage points", 100*r.lo, 100*r.hi)
        add(NAMES[r.agent]+"_simultaneous_lower", 100*r.sim_lo, "percentage points")
        add(NAMES[r.agent]+"_simultaneous_upper", 100*r.sim_hi, "percentage points")
    add("agents_with_positive_paired_interval", c.lo.gt(0).sum(), "agents")
    add("agents_with_positive_simultaneous_interval", c.sim_lo.gt(0).sum(), "agents")
    add("valid_agent_behavior_fits", p[["agent", "target"]].drop_duplicates().shape[0], "fits")
    return public_data.frame(rows)


if __name__ == "__main__":
    a = arguments("Combination text claims")
    write(overlap_counts(a.tables),a,"self_hosted_overlap_counts")
    write(values(a.tables), a, "num_combinations")
