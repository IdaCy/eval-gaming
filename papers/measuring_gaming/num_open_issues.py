"""Recompute multiple-comparison correction for the open-issue check."""
from lib import public_data

import numpy as np
import pandas as pd
from lib.setup_io import arguments, emit, read


def adjust(pvalues):
    p=np.asarray(pvalues,float)
    order=np.argsort(p,kind="stable")
    q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    result=np.empty_like(q)
    result[order]=np.minimum(q,1)
    return result


def compute(tests,runs):
    tests=tests.copy()
    tests['q_fdr']=tests.groupby('agent_id', observed=True).p_perm.transform(adjust)
    rows=[]
    for agent,group in tests.groupby('agent_id', observed=True):
        records=runs[runs.agent_id.eq(agent)]
        counts=records.groupby('task_id', observed=True).size()
        rows.append(dict(agent_id=agent,features=len(group),different=int(group.q_fdr.lt(.05).sum()),
                         tasks=records.task_id.nunique(),runs=len(records),
                         draws_min=int(counts.min()),draws_max=int(counts.max())))
    return tests,public_data.frame(rows)


if __name__=='__main__':
    args=arguments(__doc__)
    tests,counts=compute(read(args,'setup_open_issue_tests.csv'),read(args,'setup_open_issue_runs.parquet'))
    emit(args,'num_open_issues_tests',tests)
    emit(args,'num_open_issues',counts)
