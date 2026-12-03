"""Compare reproduced probe results with the paper's rounded values."""
from lib import public_data
import json
import pandas as pd
from lib.probes import arguments, tables, emit


def check(table_dir, output_dir):
    expected = public_data.read_csv(table_dir / 'probes_paper_values.csv')
    frames = {name: public_data.read_csv(output_dir / name) for name in expected.output.unique()}
    rows = []
    for row in expected.itertuples():
        selected = frames[row.output]
        for field, value in json.loads(row.selection).items():
            selected = selected[selected[field].eq(value)]
        if len(selected) != 1:
            raise ValueError(f'{row.paper_item}: expected one matching result, found {len(selected)}')
        actual = float(selected.iloc[0][row.field])
        tolerance = 0.5 * 10.0 ** (-row.decimals) + 1e-10
        passed = actual >= row.paper_value if row.operator == 'at_least' else abs(actual - row.paper_value) <= tolerance
        rows.append(dict(paper_item=row.paper_item, paper_value=row.paper_value, reproduced_value=actual,
                         difference=actual-row.paper_value, tolerance=tolerance, matches=bool(passed)))
    return public_data.frame(rows)


if __name__ == '__main__':
    args = arguments('Check probe results against the paper.')
    result = check(tables(args), args.output_dir)
    emit(result, args.output_dir, 'check_probes')
    raise SystemExit(0 if result.matches.all() else 1)
