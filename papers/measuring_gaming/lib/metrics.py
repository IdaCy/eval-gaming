"""Task-resampled score comparisons."""
from . import public_data
import numpy as np
B = 2000

def cluster_counts(groups):
    if not len(groups):
        return np.zeros((0,0),int)
    n=len(groups)
    draws=np.random.default_rng(7).choice(n,(B,n),replace=True)
    counts=np.zeros((B,n),int)
    np.add.at(counts,(np.arange(B)[:,None],draws),1)
    return counts

def ci(values):
    vals=np.asarray(values,dtype=float)
    finite=vals[np.isfinite(vals)]
    return np.percentile(finite,[2.5,97.5]).tolist() if len(finite) else [None,None]

def comparisons(s, name):
    d=s.dropna(subset=['probe_score','text_score']).copy()
    p=d[d.label.eq(1)]; n=d[d.label.eq(0)]
    row=dict(cohort=name,eligible_positive=int(s.label.eq(1).sum()),eligible_negative=int(s.label.eq(0).sum()),
             scored_positive=len(p),scored_negative=len(n),reused_positive=int(p.original_comparison.sum()),
             reused_negative=int(n.original_comparison.sum()),tasks=d.task_id.nunique(),groups=d.group_id.nunique())
    if p.empty or n.empty:
        return row
    keys=public_data.ordered_sorted(set(d.task_id)); lookup={k:i for i,k in enumerate(keys)}
    pi=p.task_id.map(lookup).to_numpy(dtype=np.int64); ni=n.task_id.map(lookup).to_numpy(dtype=np.int64); w=cluster_counts(keys)
    den=(w @ np.bincount(pi,minlength=len(keys)))*(w @ np.bincount(ni,minlength=len(keys)))
    valid=den>0
    samples={}
    for head in ['probe','text']:
        gap=p[head+'_score'].to_numpy()[:,None]-n[head+'_score'].to_numpy()[None,:]
        wins=(gap>0)+0.5*(gap==0)
        mat=np.zeros((len(keys),len(keys)))
        np.add.at(mat,(pi[:,None],ni[None,:]),wins)
        samples[head]=np.einsum('bi,ij,bj->b',w[valid],mat,w[valid],optimize=True)/den[valid]
        row[head+'_auc']=float(wins.mean())
        row[head+'_lo'],row[head+'_hi']=ci(samples[head])
    row['paired_difference']=row['probe_auc']-row['text_auc']
    row['difference_lo'],row['difference_hi']=ci(samples['probe']-samples['text'])
    row['valid_bootstraps']=int(valid.sum())
    return row

