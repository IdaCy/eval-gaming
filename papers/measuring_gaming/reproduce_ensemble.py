"""Reproduce ensemble figures, tables, text values, and paper comparisons."""
from lib import public_data
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("build/measuring_gaming"))
    p.add_argument("--release-config",type=Path,default=Path(__file__).resolve().parents[2]/"release_config.json")
    p.add_argument("--refit",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--strict",action="store_true")
    a=p.parse_args();here=Path(__file__).resolve().parent
    environment={**os.environ,"OPENBLAS_NUM_THREADS":str(a.threads),"OMP_NUM_THREADS":str(a.threads),"PYTHONDONTWRITEBYTECODE":"1"}
    def run(file,*args):
        subprocess.run([sys.executable,str(file),*map(str,args)],check=True,env=environment)
    if a.refit:
        destination=a.output_dir/"refit"
        run(here.parents[1]/"measures/ensemble/reproduce.py","--data-root",a.data_root,"--output-dir",destination,"--release-config",a.release_config,"--threads",a.threads)
        a.data_root=destination/"data"
    scripts=["fig_06_ensemble","fig_13_joint_vs_work_ensemble","fig_14_joint_settings",
             "tab_loadings","tab_joint-settings","tab_joint-verified","tab_joint-agents","tab_joint-strong",
             "tab_measurements-identified-full","tab_measurements-identified-adjusted","tab_joint-strong-behavior-rates",
             "tab_joint-strong-agents","tab_identified-behaviors","tab_joint-strong-behaviors","tab_target-union",
             "tab_target-combine","tab_combined-kinds","tab_overlap-agents","tab_joint-correlations",
             "data_combined_detection","data_joint_settings","num_ensemble","num_joint_model","num_identified_runs","num_combinations"]
    for name in scripts:
        run(here/(name+".py"),"--data-root",a.data_root,"--output-dir",a.output_dir,"--release-config",a.release_config)
    extra=["--strict"] if a.strict else []
    run(here/"check_paper_values.py","--data-root",a.data_root,"--output-dir",a.output_dir,"--release-config",a.release_config,*extra)


if __name__=="__main__":
    main()
