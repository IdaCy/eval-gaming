"""Check held-out posterior amounts against the stored ensemble scores."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
try:
    from . import common
except ImportError:
    import common


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=Path("data"))
    p.add_argument("--output-root")
    p.add_argument("--name",default="full")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();root=common.configure(a.data_root,a.output_root)
    torch.set_num_threads(a.threads)
    r,obs,inst,design,model,cfg=common.rebuild(a.name,state=None,grid=common.SCORE_GRID)
    states=torch.load(root/"fits"/a.name/"state_folds.pt",weights_only=True)
    _,_,n_items=common.kind_masks(obs,inst,len(r))
    dep=(r.arm.eq("D").to_numpy() & (n_items>0)).astype(int)
    ndep=np.bincount(design.run_pair,weights=dep,minlength=len(design.pair_keys))[design.run_pair]
    anchored=r.arm.eq("D").to_numpy() | (ndep>0)
    fold=r[common.fold_column(cfg)].to_numpy()
    amounts=np.full(len(r),np.nan)
    with torch.no_grad():
        for k,state in states.items():
            model.load(state)
            ok=(fold==k)&(n_items>0)&anchored
            amounts[ok]=model.posterior()[0][ok]
    keys=["run_id"]
    original=pd.read_parquet(a.data_root/"measuring_gaming/tables/ensemble_main_scores.parquet",columns=keys+["eap"])
    new=r[keys].copy();new["recomputed"]=amounts
    z=original.merge(new,on=keys,validate="one_to_one")
    error=np.abs(z.eap-z.recomputed)
    result=pd.DataFrame([dict(item="max_absolute_score_difference",value=error.max()),dict(item="scores_compared",value=error.notna().sum()),dict(item="missingness_disagreements",value=(z.eap.isna()!=z.recomputed.isna()).sum())])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(a.output,index=False)
    print(result.to_csv(index=False),end="")


if __name__=="__main__":
    main()
