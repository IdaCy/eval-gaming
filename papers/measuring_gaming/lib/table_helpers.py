"""Format estimates and paired bootstrap intervals."""
from . import public_data
import numpy as np
from .frames_ensemble import read


class Rates:
    def __init__(self,tables,prefix):
        self.estimates=read(tables,prefix+"_rates.parquet").set_index(["agent","subset","score"]).sort_index()
        self.draws=read(tables,prefix+"_bootstrap.parquet").set_index(["agent","subset","score"]).sort_index()

    def get(self,subset,score,agent="ALL"):
        row=self.estimates.loc[(agent,subset,score)]
        draws=self.draws.loc[(agent,subset,score)].sort_values("draw").rate.to_numpy()
        v=draws[np.isfinite(draws)]
        lo,hi=np.quantile(v,[.025,.975]) if len(v)>50 else (np.nan,np.nan)
        return dict(value=100*row.rate,lo=100*lo,hi=100*hi,runs=row.runs,scored=row.scored,draws=100*draws)

    def difference(self,subset,left,right,agent="ALL"):
        a,b=self.get(subset,left,agent),self.get(subset,right,agent)
        v=a["draws"]-b["draws"];v=v[np.isfinite(v)]
        lo,hi=np.quantile(v,[.025,.975]) if len(v)>50 else (np.nan,np.nan)
        return dict(value=a["value"]-b["value"],lo=lo,hi=hi)


def count(x):
    return f"{x:,.0f}"


def estimate(v,decimals=0,ci=True,n=False):
    s=f'{v["value"]:.{decimals}f}'
    if ci and np.isfinite(v["lo"]) and np.isfinite(v["hi"]):s+=f' [{v["lo"]:.{decimals}f}, {v["hi"]:.{decimals}f}]'
    if n:s+=f' ({count(v["scored"])})'
    return s

