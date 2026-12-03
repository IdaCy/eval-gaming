"""Share of runs ranked most unusual among their deployment comparisons."""
from . import public_data
from pathlib import Path
import numpy as np
import pandas as pd
from .single_measures_ensemble import prepare

BOOTSTRAP_REPLICATES=400

def run(tables, output, NS=10, B_=BOOTSTRAP_REPLICATES):
    d=prepare(tables,NS)
    r=d["r"]
    x=d["x"]
    K=d["K"]
    n=d["n"]
    ag=d["ag"]
    fo=d["fo"]
    isD=d["isD"]
    SP=d["SP"]
    SUB=d["SUB"]
    SN=d["SN"]
    AG=d["AG"]
    agi=d["agi"]
    NAMES=d["NAMES"]
    NS=d["NS"]
    r6 = r[K + ["M6a"]]
    x = x.merge(r6, on=K, how="left", validate="one_to_one")
    m6 = x.M6a.to_numpy(float); top = m6 >= 1 - 1e-9; sc = np.isfinite(m6)
    def shares(rows):
        out = np.full((NS, len(AG) + 1, len(SN), 2), np.nan)
        for s in range(1, NS + 1):
            V, valid = SP[s]; rr = rows[valid[rows]]
            for q, sn in enumerate(SN):
                m = SUB[sn][rr] & sc[rr]
                for A in range(len(AG) + 1):
                    mm = m if A == len(AG) else m & (agi[rr] == A)
                    if mm.sum(): out[s - 1, A, q] = [top[rr][mm].mean(), mm.sum()]
        with np.errstate(all="ignore"): return np.nanmean(out, 0)
    allrows = np.arange(n); S = shares(allrows)
    grp = x.group_id.to_numpy(); gidx = {g: np.flatnonzero(grp == g) for g in public_data.ordered_unique(grp)}; gl = list(gidx); rng = np.random.default_rng(11)
    BS = np.full((B_,) + S.shape, np.nan)
    for bi in range(B_):
        rows = np.concatenate([gidx[g] for g in rng.choice(gl, len(gl))]); BS[bi] = shares(rows)
    rows=[]
    for A,agent in enumerate(AG+["ALL"]):
        for q,subset in enumerate(SN):
            v=BS[:,A,q,0];v=v[np.isfinite(v)]
            lo,hi=np.quantile(v,[.025,.975])*100 if len(v)>50 else (np.nan,np.nan)
            rows.append(dict(agent=agent,subset=subset,share=100*S[A,q,0],lo=lo,hi=hi,n=S[A,q,1]))
    out=public_data.frame(rows)
    Path(output).mkdir(parents=True,exist_ok=True)
    out.to_csv(Path(output)/"ranking_rates_all.csv",index=False)
    out[out.agent.eq("ALL")].drop(columns="agent").to_csv(Path(output)/"ranking_rates.csv",index=False)
    return out
