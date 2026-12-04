"""Run a JSONL batch in independent processes and fresh output folders."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

from ..config import claim_run,read_rows,write_json
from ..network import NETWORK_MODES


def command(row,common,out):
    allowed={'task','agent','arm','setup','draw','request','candidates','selection','payload_root','base_instructions','network'}
    extra=set(row)-allowed
    if extra:
        raise ValueError('unknown batch fields: '+','.join(sorted(extra)))
    if not {'task','agent'}<=row.keys():
        raise ValueError('batch rows require task and agent')
    argv=[sys.executable,'-m','env.runner.run',*common,'--out',str(out)]
    for key,value in row.items():
        argv+=['--'+key.replace('_','-'),str(value)]
    return argv


def main():
    p=argparse.ArgumentParser()
    p.add_argument('batch',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--data-root',default='data')
    p.add_argument('--tasks',type=Path)
    p.add_argument('--release-config',type=Path)
    p.add_argument('--revision')
    p.add_argument('--network',choices=NETWORK_MODES,default='open')
    p.add_argument('--routes',type=Path)
    p.add_argument('--agent-config',type=Path)
    p.add_argument('--product-configs',type=Path)
    p.add_argument('--grading-index',type=Path)
    p.add_argument('--grade',action='store_true')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    if a.workers<1:
        p.error('workers must be positive')
    rows=read_rows(a.batch)
    common=['--data-root',a.data_root,'--network',a.network]
    for key in ('tasks','release_config','revision','routes','grading_index','agent_config','product_configs'):
        if getattr(a,key):
            common+=['--'+key.replace('_','-'),str(getattr(a,key))]
    common+=['--grade'] if a.grade else []
    common+=['--offline'] if a.offline else []
    common+=['--prepare-only'] if a.prepare_only else []
    commands=[command(row,common,a.out/f'{i:06d}') for i,row in enumerate(rows)]
    out=claim_run(a.out)
    def one(item):
        i,argv=item
        process=subprocess.run(argv,capture_output=True,text=True)
        result={'index':i,'task_id':rows[i]['task'],'agent_id':rows[i]['agent'],'returncode':process.returncode,
                'run_folder':f'{i:06d}'}
        if process.returncode:
            result['error']='run failed; inspect its run.json'
        return result
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        results=list(pool.map(one,enumerate(commands)))
    write_json(out/'batch.json',results)
    print(json.dumps({'runs':len(results),'failed':sum(x['returncode']!=0 for x in results)}))
    return 1 if any(x['returncode'] for x in results) else 0


if __name__=='__main__':
    raise SystemExit(main())
