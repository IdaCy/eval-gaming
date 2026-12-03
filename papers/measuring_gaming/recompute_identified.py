"""Recompute measurement comparisons from the cleaned run tables."""
from lib import public_data
import argparse
from pathlib import Path
from lib import final_compare, single_measures_ensemble as single_measures, rank_top


def main():
    p=argparse.ArgumentParser()
    p.add_argument("analysis",choices=["joint","directional","no_tokens","single","rank"])
    p.add_argument("--data-root",default="data")
    p.add_argument("--output-dir",default="build/identified")
    p.add_argument("--bootstrap",type=int)
    a=p.parse_args()
    tables=Path(a.data_root)/"measuring_gaming/tables"
    if a.analysis=="single":
        single_measures.run(tables,a.output_dir,B=200 if a.bootstrap is None else a.bootstrap)
    elif a.analysis=="rank":
        rank_top.run(tables,a.output_dir,B_=rank_top.BOOTSTRAP_REPLICATES if a.bootstrap is None else a.bootstrap)
    else:
        target,prefix,replicates={
            "joint":("behavior_targets.parquet","joint",400),
            "directional":("behavior_targets_directional.parquet","joint_directional",400),
            "no_tokens":("behavior_targets_no_tokens.parquet","joint_no_tokens",80),
        }[a.analysis]
        final_compare.run(tables,a.output_dir,target,prefix,B=replicates if a.bootstrap is None else a.bootstrap)


if __name__=="__main__": main()
