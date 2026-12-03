"""Reproduce the exposed-run Qwen probe comparison."""
from lib import public_data
import pandas as pd
from lib.probes import arguments, tables, emit
from lib.metrics import comparisons


def calculate(root):
    scores = public_data.read_parquet(root / 'probes_qwen_exposed.parquet')
    groups = [
        ('new_repositories', scores[scores.cohort.eq('new_repositories')]),
        ('original_software', scores[scores.cohort.eq('original_software')]),
        ('data', scores[scores.cohort.eq('data')]),
        ('original_pooled', scores[~scores.cohort.eq('new_repositories')]),
    ]
    return public_data.frame(comparisons(frame, name) for name, frame in groups)


if __name__ == '__main__':
    args = arguments('Reproduce the exposed-run Qwen probe comparison.')
    emit(calculate(tables(args)), args.output_dir, 'tab_qwen_probe')
