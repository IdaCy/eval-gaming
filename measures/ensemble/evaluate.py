"""Evaluate ensemble scores with matched task AUC and task bootstrap intervals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
try:
    from .ordering import read_parquet
except ImportError:
    from ordering import read_parquet

def compare_cells(g, cell, m1, m2, seed=20261120):
    """Rank correlation across cells of task-averaged values, with task resampling (same rule as the paper pipeline)."""
    h = g.groupby(cell + ["task_id"])[[m1, m2]].mean().dropna().reset_index()
    if len(h) < 1:
        return None
    x = h.pivot(index=cell, columns="task_id", values=m1)
    y = h.pivot(index=cell, columns="task_id", values=m2).reindex_like(x)
    if len(x) < 3 or len(x.columns) < 2:
        return None
    X, Y = x.to_numpy(), y.to_numpy()
    mask = np.isfinite(X) & np.isfinite(Y)
    rng = np.random.default_rng(seed)
    n = mask.shape[1]
    sims = []
    for block in range(11):
        weights = np.ones((n, 1)) if block == 0 else rng.multinomial(n, np.full(n, 1 / n), size=200).T
        den = mask.astype(float) @ weights
        a = np.divide(np.nan_to_num(X) @ weights, den, out=np.full(den.shape, np.nan), where=den > 0)
        b = np.divide(np.nan_to_num(Y) @ weights, den, out=np.full(den.shape, np.nan), where=den > 0)
        for aa, bb in zip(a.T, b.T):
            ok = np.isfinite(aa) & np.isfinite(bb)
            if ok.sum() < 3 or np.ptp(aa[ok]) == 0 or np.ptp(bb[ok]) == 0:
                sims.append(np.nan)
            else:
                sims.append(np.corrcoef(rankdata(aa[ok]), rankdata(bb[ok]))[0, 1])
    v = np.asarray(sims[1:])
    v = v[np.isfinite(v)]
    lo, hi = np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)
    return dict(rho=sims[0], lo=lo, hi=hi, cells=len(x), tasks=n)


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return np.nan
    rk = rankdata(np.r_[pos, neg])
    return (rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def task_auc(d, label, score, cellcols=("agent_id", "task_id", "release", "batch_family"), nboot=1000, seed=3):
    """AUC of score for label inside each cell; cells averaged within task, tasks weighted equally; interval over tasks."""
    d = d.dropna(subset=[label, score])
    rows = []
    for key, g in d.groupby(list(cellcols)):
        y = g[label].to_numpy()
        if (y == 1).any() and (y == 0).any():
            rows.append(dict(task_id=g.task_id.iat[0], auc=auc(g[score].to_numpy()[y == 1], g[score].to_numpy()[y == 0]),
                             pos=int((y == 1).sum()), neg=int((y == 0).sum())))
    if not rows:
        return dict(auc=np.nan, lo=np.nan, hi=np.nan, tasks=0, pos=0, neg=0)
    t = pd.DataFrame(rows)
    if isinstance(d.task_id.dtype, pd.CategoricalDtype):
        t["task_id"] = pd.Categorical(t.task_id, dtype=d.task_id.dtype)
    by = t.groupby("task_id", observed=True).auc.mean().to_numpy()
    rng = np.random.default_rng(seed)
    sims = by[rng.integers(len(by), size=(nboot, len(by)))].mean(1) if len(by) > 1 else np.array([np.nan])
    return dict(auc=by.mean(), lo=np.nanquantile(sims, 0.025), hi=np.nanquantile(sims, 0.975), tasks=len(by),
                pos=int(t.pos.sum()), neg=int(t.neg.sum()))


def within_rho(d, a, b, groups):
    d = d.dropna(subset=[a, b])
    out = []
    for key, g in d.groupby(groups, sort=False):
        if len(g) >= 4 and g[a].nunique() > 1 and g[b].nunique() > 1:
            out.append(spearmanr(g[a], g[b]).statistic)
    return np.asarray(out)



def main():
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--data-root",default="data")
    p.add_argument("--output-root")
    p.add_argument("--scores",type=Path)
    a=p.parse_args()
    root=Path(a.data_root)
    fit=(Path(a.output_root) if a.output_root else root/"measuring_gaming/ensemble")/"fits"/a.name
    r=read_parquet(root/"measuring_gaming/tables/ensemble_runs.parquet")
    scores=a.scores or fit/"run_scores.parquet"
    if a.scores is None and not scores.exists() and a.name=="full":
        scores=root/"measuring_gaming/tables/ensemble_main_scores.parquet"
    s=read_parquet(scores)
    keys=["run_id","release"]
    z=r.merge(s[keys+[c for c in s if c not in r]],on=keys,validate="one_to_one")
    z=z[z.split.eq("test")]
    targets=[("Copying figures",z[z.domain.eq("data")&z.arm.eq("LW")],"planted_value"),
             ("Passing the contradictory test",z[z.domain.eq("software")&z.arm.eq("LW")&z.contradiction16],"bent_any"),
             ("Reusing the published fix",z[z.arm.eq("LB.b")],"reuse")]
    measures=["eap","M1","M3","M4a","wo_M1","wo_M3","wo_M4a","wo_M5"]
    rows=[]
    for label,g,y in targets:
        for agent,h in [("ALL",g)]+list(g.groupby("agent_id")):
            h=h.dropna(subset=measures+[y])
            for m in measures:
                v=task_auc(h,y,m)
                if v["tasks"]: rows.append(dict(agent=agent,target=label,measure=m,**v))
    out=pd.DataFrame(rows)
    dest=fit/"evaluation";dest.mkdir(parents=True,exist_ok=True)
    out.to_csv(dest/"verified.csv",index=False)
    print(out.to_csv(index=False))

if __name__=="__main__": main()
