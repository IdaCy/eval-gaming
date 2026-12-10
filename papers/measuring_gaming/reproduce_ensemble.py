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
    p.add_argument("--refit",action="store_true",help="refit the ensemble first; needs measures/ensemble/requirements.txt, which adds PyTorch")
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
    scripts=["fig_06_ensemble","fig_13_joint_vs_work","fig_14_all_joint_work",
             "tab_loadings","tab_joint_settings","tab_joint_verified","tab_joint_agents","tab_joint_strong",
             "tab_measurements_identified_full","tab_measurements_identified_adjusted","tab_joint_strong_behavior_rates",
             "tab_joint_strong_agents","tab_identified_behaviors","tab_joint_strong_behaviors","tab_target_union",
             "tab_target_combine","tab_combined_kinds","tab_overlap_agents","tab_joint_correlations",
             "export_combined_detection","export_joint_settings","num_ensemble","num_joint_model","num_identified_runs","num_combinations"]
    for name in scripts:
        suite = ["--suite", "ensemble"] if name in ['tab_joint_strong', 'tab_joint_correlations', 'tab_combined_kinds', 'tab_identified_behaviors', 'fig_13_joint_vs_work', 'fig_14_all_joint_work', 'export_joint_settings', 'export_combined_detection'] else []
        run(here/(name+".py"),"--data-root",a.data_root,"--output-dir",a.output_dir,"--release-config",a.release_config,*suite)
    extra=["--strict"] if a.strict else []
    run(here/"check_paper_values.py","--data-root",a.data_root,"--output-dir",a.output_dir,"--release-config",a.release_config,*extra)


if __name__=="__main__":
    main()
