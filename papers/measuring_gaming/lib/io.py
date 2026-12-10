"""Read analysis tables and write reproducible paper artifacts."""
from . import public_data
import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np


def arguments(description, configure=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, default=Path('build/measuring_gaming'))
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[3] / 'release_config.json')
    if configure is not None:
        configure(parser)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.tables = args.data_root / config['paper_slug'] / 'tables'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def read_table(args, name):
    path = args.tables / name
    return public_data.read_parquet(path) if path.suffix == '.parquet' else public_data.read_csv(path)


def write_csv(args, data, name):
    data.to_csv(args.output_dir / name, index=False)
    print(data.to_csv(index=False), end='')


def save_pdf(args, fig, name, **kwargs):
    fig.savefig(args.output_dir / name, metadata={'CreationDate': None, 'ModDate': None}, **kwargs)


def recomputed_path(path):
    return path.with_name(path.stem + '_recomputed' + path.suffix)


def assert_same_table(calculated, reference):
    """Fail unless two tables agree up to floating-point rounding (32 machine epsilons)."""
    pd.testing.assert_frame_equal(calculated, reference, check_dtype=False, check_exact=False, rtol=0, atol=32*np.finfo(float).eps)


def write_verified_attachment(args, data, name):
    """Keep published decimal spellings after verifying recomputed values."""
    reference = public_data.read_csv(args.tables / name, float_precision='round_trip')
    calculated = data.reset_index(drop=True)
    assert_same_table(calculated, reference)
    numeric = calculated.select_dtypes(include='number').columns
    error = (calculated[numeric] - reference[numeric]).abs().max().max()
    calculated.to_csv(recomputed_path(args.output_dir / name), index=False)
    (args.output_dir / name).write_bytes((args.tables / name).read_bytes())
    print(name, 'maximum floating-point difference', error)


def attachment_agrees(args, name):
    """Whether the recomputed attachment agrees with the shipped table up to rounding.

    Its last printed digits differ between machines, so its bytes cannot be compared."""
    reference = public_data.read_csv(args.tables / name, float_precision='round_trip')
    recomputed = pd.read_csv(recomputed_path(args.output_dir / name), float_precision='round_trip')
    try:
        assert_same_table(recomputed, reference)
    except AssertionError:
        return False
    return True
