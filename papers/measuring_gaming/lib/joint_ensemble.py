"""Task-matched changes and rank correlations for the joint model."""
from . import public_data
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
from .frames_ensemble import read,K,NAMES

MIN_WITHIN_RUNS=4

def corr_task(h,x,y):
    h=h.dropna(subset=[x,y]).groupby(['setting','stratum','task_id'], observed=True)[[x,y]].mean()
    ra=h[x].unstack('task_id'); rb=h[y].unstack('task_id').reindex_like(ra)
    a,b=ra.to_numpy(),rb.to_numpy();mask=np.isfinite(a)&np.isfinite(b);n=a.shape[1];points=a.shape[0]
    def ranks(aa,bb):
        ok=np.isfinite(aa)&np.isfinite(bb);aa=aa[ok];bb=bb[ok]
        return np.corrcoef(rankdata(aa),rankdata(bb))[0,1] if len(aa)>=3 and np.ptp(aa)>0 and np.ptp(bb)>0 else np.nan
    m=ranks(np.nanmean(a,axis=1),np.nanmean(b,axis=1))
    lo=hi=np.nan
    if np.isfinite(m) and n>1:
        values=[];rng=np.random.default_rng(1954)
        a=np.nan_to_num(a);b=np.nan_to_num(b)
        for _ in range(10):
            w=rng.multinomial(n,np.ones(n)/n,200).T
            d=mask@w
            with np.errstate(invalid='ignore',divide='ignore'):
                aa=(a@w)/d;bb=(b@w)/d
            values.extend(ranks(v,u) for v,u in zip(aa.T,bb.T))
        valid=np.array(values);valid=valid[np.isfinite(valid)]
        if len(valid):lo,hi=np.quantile(valid,[.025,.975])
    return dict(n=points,tasks=n,rho=m,lo=lo,hi=hi)
def changes(z,x,y):
    keys=['agent_id','setting','stratum','task_id','cell']
    q=z.dropna(subset=[x,y]).groupby(keys+['y'], observed=True)[[x,y]].mean().unstack('y').dropna()
    return (q.xs(1,axis=1,level='y')-q.xs(0,axis=1,level='y')).reset_index().groupby(keys[:-1],as_index=False, observed=True)[[x,y]].mean()

def paired_runs(tables):
    z=read(tables,"joint_work_predictions.parquet")
    scores=read(tables,"ensemble_main_scores.parquet").query("split=='test'")
    return z.merge(scores[K+["eap","p95"]],on=K,validate="many_to_one").dropna(subset=["p95","eap"])

def task_changes(tables):
    return changes(paired_runs(tables),"flag","p95")

def points(tables):
    return task_changes(tables).groupby(["agent_id","setting","stratum"], observed=True).agg(tasks=("task_id","nunique"),work=("flag","mean"),joint=("p95","mean")).reset_index()

def agent_correlations(tables):
    paired=paired_runs(tables);tasks=changes(paired,"flag","p95")
    rows=[]
    for ag,g in tasks.groupby("agent_id", observed=True):
        row=corr_task(g,"flag","p95")
        ss=paired[paired.agent_id.eq(ag)&paired.y.eq(1)].dropna(subset=["eap","distribution_probability","setting","stratum"])
        groups=[]
        for _,v in ss.groupby(["setting","stratum"], observed=True):
            by_task=[]
            for _,u in v.groupby(["task_id","cell"], observed=True):
                if len(u)>=MIN_WITHIN_RUNS and u.eap.nunique()>1 and u.distribution_probability.nunique()>1:
                    by_task.append(spearmanr(u.eap,u.distribution_probability).statistic)
            if by_task:groups.append(np.mean(by_task))
        rows.append(dict(agent=ag,**row,within=float(np.median(groups)) if groups else np.nan,within_groups=len(groups)))
    return public_data.frame(rows)
