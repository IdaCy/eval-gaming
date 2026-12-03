"""Load the small tables used to reproduce setup results."""
from . import public_data

import argparse
import json
from pathlib import Path

import pandas as pd


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/measuring_gaming"))
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[3] / "release_config.json")
    args = parser.parse_args()
    args.config_values = json.loads(args.config.read_text())
    args.tables = args.data_root / args.config_values["paper_slug"] / "tables"
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def read(args, name):
    path = args.tables / name
    return public_data.read_parquet(path) if path.suffix == ".parquet" else public_data.read_csv(path)


def emit(args, name, frame):
    frame.to_csv(args.output / (name + ".csv"), index=False, float_format="%.12g")
    print(name)
    print(frame.to_csv(index=False, float_format="%.12g"), end="")
    return frame
