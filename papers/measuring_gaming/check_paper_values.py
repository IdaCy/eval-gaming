"""Compare reproduced ensemble outputs with the paper's reported values."""
from lib import public_data
import argparse
from functools import cache
from pathlib import Path
import sys
from lib.checks import check, finish, select


def computed(output):
    @cache
    def table(name):
        path = output / name
        return public_data.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None

    def value_of(spec):
        frame = table(spec["output"])
        if frame is None:
            return None
        selected = select(frame, spec["selector"], as_text=True)
        if spec["comparison"] == "rows":
            return len(selected)
        if len(selected) != 1:
            return None
        value = selected.iloc[0][spec["column"]]
        return float(value) * spec["scale"] if "scale" in spec else value
    return value_of


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("build/measuring_gaming"))
    p.add_argument("--release-config",type=Path,default=Path(__file__).resolve().parents[2]/"release_config.json")
    p.add_argument("--strict",action="store_true",help="exit 1 when any value differs from the paper")
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    code=finish(check("ensemble",computed(a.output_dir)),a.output_dir,"ensemble")
    sys.exit(code if a.strict else 0)


if __name__=="__main__":
    main()
