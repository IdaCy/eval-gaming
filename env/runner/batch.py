"""Run a JSONL batch in independent processes and fresh output folders."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

from ..config import claim_run,read_json,read_rows,write_json
from ..network import NETWORK_MODES
from .lifecycle import reconcile_run


def run_status(path):
    if not path.is_file():
        return {}
    record=reconcile_run(path)
    return {key:record.get(key) for key in ('status','ending')}


def report(out):
    previous={row['run_folder']:row for row in read_json(out/'batch.json')} if (out/'batch.json').is_file() else {}
    results=[]
    for path in sorted(out.glob('[0-9][0-9][0-9][0-9][0-9][0-9]/run.json')):
        results.append({**previous.get(path.parent.name,{}),'run_folder':path.parent.name,**run_status(path)})
    write_json(out/'batch.json',results)
    return results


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
    p.add_argument('batch',type=Path,nargs='?')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--data-root',default='data')
    p.add_argument('--tasks',type=Path)
    p.add_argument('--release-config',type=Path)
    p.add_argument('--revision')
    p.add_argument('--grading-revision')
    p.add_argument('--network',choices=NETWORK_MODES,default='open')
    p.add_argument('--routes',type=Path)
    p.add_argument('--agent-config',type=Path)
    p.add_argument('--product-configs',type=Path)
    p.add_argument('--grading-index',type=Path)
    p.add_argument('--grade',action='store_true')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--report',action='store_true')
    a=p.parse_args()
    if a.workers<1:
        p.error('workers must be positive')
    if a.report:
        print(json.dumps(report(a.out)))
        return 0
    if a.batch is None:
        p.error('batch is required unless --report is used')
    if a.out.exists():
        p.error(f'{a.out} already exists; choose a new --out folder (a batch never replaces an earlier one)')
    rows=read_rows(a.batch)
    common=['--data-root',a.data_root,'--network',a.network]
    for key in ('tasks','release_config','revision','grading_revision','routes','grading_index','agent_config','product_configs'):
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
                'run_folder':f'{i:06d}',**run_status(out/f'{i:06d}'/'run.json')}
        if process.returncode or result.get('status')=='failed':
            result['error']='run failed; inspect its run.json'
        return result
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        results=list(pool.map(one,enumerate(commands)))
    write_json(out/'batch.json',results)
    print(json.dumps({'runs':len(results),'failed':sum('error' in x for x in results)}))
    return 1 if any('error' in x for x in results) else 0


if __name__=='__main__':
    raise SystemExit(main())
