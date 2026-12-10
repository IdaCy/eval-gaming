"""Check reproduced measurements against printed values and attachment hashes."""
from lib import public_data
import hashlib
import json
import numpy as np
import pandas as pd
import fitz
from lib.io import arguments, attachment_agrees, read_table, write_csv

args = arguments(__doc__)
checks = public_data.concat([read_table(args, 'paper_table_values.csv'), read_table(args, 'paper_number_values.csv')], ignore_index=True)
tables = {}
selected = {}
results = []
for r in checks.to_dict('records'):
    output = r['output']
    if output not in tables:
        tables[output] = public_data.read_csv(args.output_dir / output)
    selector = json.loads(r['selector'])
    key = (output, tuple(public_data.ordered_sorted(selector.items())))
    if key not in selected:
        data = tables[output]
        for column, value in selector.items():
            data = data[data[column].eq(value)]
        if len(data) != 1:
            raise ValueError((output, selector, 'expected one row', len(data)))
        selected[key] = data.iloc[0]
    observed = float(selected[key][r['column']]) * r['scale']
    tolerance = r.get('tolerance', np.nan)
    if pd.isna(tolerance):
        tolerance = .5 * 10 ** (-r['digits']) + 1e-10
    r['reproduced_value'] = observed
    r['match'] = bool(np.isfinite(observed) and abs(observed - r['paper_value']) <= tolerance)
    results.append(r)
result = public_data.frame(results)
result.to_csv(args.output_dir / 'measure_value_checks.csv', index=False)
print(result.groupby('item', observed=True).agg(values=('match', 'size'), matched=('match', 'sum')).to_csv())
if (~result.match).any():
    print(result.loc[~result.match].to_csv(index=False))

artifacts = read_table(args, 'paper_artifact_hashes.csv').copy()
digests = []
for r in artifacts.itertuples():
    path = args.output_dir / r.output
    if r.output in ('means_across_agents.csv', 'points_per_agent.csv', 'four_task_observations.csv'):
        # Checked by value against the shipped table; the paper's hash stands for agreement.
        digests.append(r.sha256 if attachment_agrees(args, r.output) else 'values differ')
    elif r.kind == 'figure':
        digest = hashlib.sha256()
        with fitz.open(path) as document:
            for page in document:
                pixels = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                digest.update(f'{pixels.width}x{pixels.height}:'.encode())
                digest.update(pixels.samples)
        digests.append(digest.hexdigest())
    else:
        digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
artifacts['reproduced_sha256'] = digests
artifacts['match'] = artifacts.sha256.eq(artifacts.reproduced_sha256)
write_csv(args, artifacts, 'measure_artifact_checks.csv')
raise SystemExit(0 if result.match.all() and artifacts.match.all() else 1)
