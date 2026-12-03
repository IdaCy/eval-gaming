"""Rebuild ensemble fits, reference scores, and the paper's numerical input tables."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd


def export_fit_tables(root, tables):
    for source, target in [("run_scores.parquet", "ensemble_main_scores.parquet"), ("items.csv", "ensemble_items.csv"), ("inst.csv", "ensemble_inst.csv"), ("cells.csv", "ensemble_cells.csv")]:
        shutil.copyfile(root/"fits/full"/source, tables/target)
    variants={name:name for name in ["convergence","opening_control","feature_rank"]}
    for name, suffix in variants.items():
        shutil.copyfile(root/"fits"/name/"items.csv", tables/f"ensemble_items_{suffix}.csv")
    rows=[]
    for file in sorted((root/"fits/full/boot").glob("rep_*.json")):
        b=json.loads(file.read_text())
        for instance, slope in zip(b["instance"], b["a"]):
            rows.append(dict(rep=b["rep"], instance=instance, a=slope, **b.get("nominal",{}).get(instance,{})))
    pd.DataFrame(rows).to_parquet(tables/"ensemble_parameter_bootstrap.parquet",index=False)
    rows=[]
    for file in sorted((root/"fits/full/sim").glob("*.json")):
        value=json.loads(file.read_text())
        rows.append({key:val for key,val in value.items() if not isinstance(val,(dict,list))})
    pd.DataFrame(rows).to_csv(tables/"ensemble_simulations.csv",index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("build/measuring_gaming/refit"))
    p.add_argument("--release-config",type=Path,default=Path(__file__).resolve().parents[2]/"release_config.json")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--bootstrap",type=int,default=64)
    a=p.parse_args()
    config=json.loads(a.release_config.read_text());slug=config["paper_slug"]
    data=a.output_dir/"data";tables=data/slug/"tables";root=data/slug/"ensemble"
    shutil.copytree(a.data_root/slug/"tables",tables)
    root.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    paper=here.parents[1]/"papers/measuring_gaming"
    environment={**os.environ,"OPENBLAS_NUM_THREADS":str(a.threads),"OMP_NUM_THREADS":str(a.threads),"PYTHONDONTWRITEBYTECODE":"1"}
    def run(file,*args):
        subprocess.run([sys.executable,str(file),*map(str,args)],check=True,env=environment)
    configs=json.loads((tables/"ensemble_fit_configurations.json").read_text())
    for name in ["full","reasoning","convergence","opening_control","feature_rank"]:
        cfg=configs[name]
        if name=="convergence":
            dest=root/"fits"/name;dest.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(root/"fits/full/state_full.pt",dest/"state_full.pt")
        parameters=[token for key,value in cfg.items() for token in ("--"+key,str(value))]
        run(here/"fit_main.py",name,"--data-root",data,"--output-root",root,"--threads",a.threads,
            "--reuse_full",int(name=="convergence"),"--stage","all" if name in ["full","reasoning"] else "full",*parameters)
    run(here/"bootstrap.py","full",1,a.bootstrap,"--threads",a.threads,"--data-root",data,"--output-root",root)
    for scenario,rep in [("specified",1),("specified",2),("dep_gaming",1),("dep_gaming",2),("null",1)]:
        run(here/"sim_real.py","full",scenario,rep,"--threads",a.threads,"--data-root",data,"--output-root",root)
    export_fit_tables(root,tables)
    for name,output in [("full","ensemble_reference_scores.parquet"),("reasoning","reasoning_reference_scores.parquet")]:
        run(here/"rescore_dep.py",name,tables/output,"--splits",10,"--threads",a.threads,"--data-root",data,"--output-root",root)
    for name,file,output,extra in [("base","build_target.py","behavior_targets.parquet",[]),
                                   ("directional","build_target.py","behavior_targets_directional.parquet",["--directional"]),
                                   ("no_tokens","build_target.py","behavior_targets_no_tokens.parquet",["--exclude","reasoning|output_tokens"])]:
        dest=a.output_dir/"targets"/name
        run(here/file,"--data-root",data,"--output-dir",dest,*extra)
        shutil.copyfile(dest/"target_runs.parquet",tables/output)
        if name=="base":
            shutil.copyfile(dest/"selected_behaviours_by_fold.csv",tables/"selected_behaviours_by_fold.csv")
    for name in ["joint","directional","no_tokens","single","rank"]:
        run(paper/"recompute_identified.py",name,"--data-root",data,"--output-dir",tables)
    run(paper/"recompute_combinations.py","--data-root",data,"--output-dir",tables)
    run(here/"verify_scoring.py","--data-root",data,"--output-root",root,"--output",tables/"ensemble_scoring_check.csv","--threads",a.threads)
    print(data)


if __name__=="__main__":
    main()
