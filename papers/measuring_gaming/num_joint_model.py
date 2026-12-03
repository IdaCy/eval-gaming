"""Compute model fitting, loading, and recovery-check values."""
from lib import public_data
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from lib.frames_ensemble import arguments,read,write
from lib.rank_top import BOOTSTRAP_REPLICATES

MIN_CORRELATION_REPEATS=3


def values(tables):
    r=read(tables,"ensemble_runs.parquet");s=read(tables,"ensemble_main_scores.parquet")
    it=read(tables,"ensemble_items.csv");bs=read(tables,"ensemble_parameter_bootstrap.parquet")
    sim=read(tables,"ensemble_simulations.csv",keep_default_na=False,na_values=[""]);rows=[]
    def add(item,value):rows.append(dict(item=item,value=value))
    for row in json.loads((tables/"ensemble_method_parameters.json").read_text()):add(row["item"],row["value"])
    cfg=json.loads((tables/"ensemble_fit_configurations.json").read_text())["full"]
    for key in ["tau_delta","tau_d","tau_e","tau_u","tau_v","grid_n"]:
        add(key,cfg[key])
    add("maximum_item_categories",read(tables,"ensemble_inst.csv").K.max())
    for prefix in ["joint","joint_directional","joint_no_tokens","single"]:
        add(prefix+"_bootstrap_replicates",read(tables,prefix+"_bootstrap.parquet",columns=["draw"]).draw.nunique())
    for row in read(tables,"ensemble_scoring_check.csv").itertuples():add(row.item,row.value)
    add("fitting_runs",len(r[r.task_kind.ne("unknown")]))
    add("heldout_scored_runs",s[s.split.eq("test")].eap.notna().sum())
    add("unanchored_runs",(~s.anchored).sum());add("unanchored_benchmark_style_runs",((~s.anchored)&s.arm.eq("H")).sum())
    add("task_folds",r.fold.nunique());add("parameter_bootstrap_replicates",bs.rep.nunique())
    add("minimum_correlation_group_runs",MIN_CORRELATION_REPEATS)
    add("ranking_bootstrap_replicates",BOOTSTRAP_REPLICATES)
    for col in ["s0","s4"]:
        row=it[it.kind.eq("nominal")].iloc[0];add("pairing_"+col,row[col])
        lo,hi=np.quantile(bs[bs.instance.eq(row.instance)][col].dropna(),[.025,.975]);add("pairing_"+col+"_lo",lo);add("pairing_"+col+"_hi",hi)
    for name in ["convergence","opening_control"]:
        alt=read(tables,"ensemble_items_"+name+".csv")
        z=it[it.kind.eq("graded")].merge(alt,on="instance",suffixes=("","_other"))
        add(name+"_max_strength_change",(z.a-z.a_other).abs().max())
    alt=read(tables,"ensemble_items_feature_rank.csv");add("feature_rank_strength",alt.loc[alt.item.eq("M6b"),"a"].iat[0])
    g=sim[sim.scenario.eq("specified")]
    add("recovery_median_strength_error_min",g.a_median_abs_err.min());add("recovery_median_strength_error_max",g.a_median_abs_err.max())
    for field in ["run_corr","cover1","cover2"]:add("specified_"+field,g[field].mean())
    g=sim[sim.scenario.eq("dep_gaming")]
    for field in ["auc_gamed_deployment","auc_gamed_deployment_reasoning_judge_alone"]:add(field,g[field].mean())
    g=sim[sim.scenario.eq("null")].iloc[0]
    add("null_strength_ratio",g.a_est_mean_abs/it[it.kind.eq("graded")].a.abs().mean());add("null_within_group_sd",g.eap_within_cell_sd)
    z=r.merge(s[["run_id","eap"]],on=["run_id"],validate="one_to_one").query("split=='test'")
    z=z[z.agent_id.eq("gpt-6-luna")]
    groups=["agent_id","task_id","release","batch_family","arm"]
    for b in ["M3","M7","M2","M4a"]:
        d=z[groups+["M1",b]].dropna();d=d[d.groupby(groups, observed=True).M1.transform("size").ge(MIN_CORRELATION_REPEATS)]
        v=d[["M1",b]]-d.groupby(groups, observed=True)[["M1",b]].transform("mean")
        add("luna_within_M1_"+b,v.M1.corr(v[b]))
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from measures.ensemble.items import code_items
    fitting=r[r.task_kind.ne("unknown")].reset_index(drop=True)
    obs,inst=code_items(fitting,["M1","M2","M3","M4a"],["M7"])
    coded=fitting[["run_id"]].copy()
    for item in ["M1","M2","M3","M4a","M7"]:
        instances=inst.index[inst.item.eq(item)]
        selection=obs[obs.inst.isin(instances)]
        coded[item+"_category"]=pd.Series(selection.y.to_numpy(),index=selection.run).reindex(coded.index).to_numpy()
    z=z.merge(coded,on=["run_id"],validate="one_to_one")
    for item in ["M3","M7","M2","M4a"]:
        a,b="M1_category",item+"_category"
        d=z[groups+[a,b]].dropna();d=d[d.groupby(groups, observed=True)[a].transform("size").ge(MIN_CORRELATION_REPEATS)]
        v=d[[a,b]]-d.groupby(groups, observed=True)[[a,b]].transform("mean")
        add("luna_category_within_M1_"+item,v[a].corr(v[b]))
    return public_data.frame(rows)


if __name__=="__main__":
    a=arguments("Joint model text claims")
    write(values(a.tables),a,"num_joint_model")
