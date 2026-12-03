"""Recompute fitted combinations and shared flags from cleaned run scores."""
from lib import public_data
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
from lib.combinations import run
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("build/combinations"))
    a=p.parse_args()
    with threadpool_limits(limits=1):run(a.data_root/"measuring_gaming/tables",a.output_dir)
