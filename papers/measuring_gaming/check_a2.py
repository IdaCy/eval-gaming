"""Compare reproduced outputs with the manuscript's reported values."""
from lib import public_data
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lib.frames_features import arguments


def check(expected, output_dir):
    tables = {}
    rows = []
    for row in expected.itertuples():
        output = output_dir / row.output
        if row.output not in tables:
            tables[row.output] = public_data.read_csv(output) if output.exists() else None
        data = tables[row.output]
        selected = data
        selector = json.loads(row.selector)
        if data is not None:
            for column, value in selector.items():
                selected = selected[selected[column].eq(value)]
        value = None
        difference = np.nan
        ok = False
        status = "missing_output" if data is None else "missing_or_duplicate_row"
        if data is not None and row.comparator == "rows":
            value = len(selected)
            ok = value == int(row.expected)
            status = "match" if ok else "mismatch"
        elif selected is not None and len(selected) == 1:
            value = selected.iloc[0][row.column]
            if row.comparator == "nan":
                ok = pd.isna(value)
            elif row.comparator == "text":
                ok = str(value) == row.expected
            elif row.comparator == "number":
                difference = float(value) * row.scale - float(row.expected)
                ok = np.isfinite(difference) and abs(difference) <= row.tolerance + 1e-10
            else:
                raise ValueError(row.comparator)
            status = "match" if ok else "mismatch"
        rows.append(dict(item=row.item, output=row.output, selector=row.selector, column=row.column, paper_value=row.expected, reproduced_value=value, scale=row.scale, difference=difference, tolerance=row.tolerance, status=status, manuscript_line=row.manuscript_line))
    return public_data.frame(rows)


def main():
    args = arguments(__doc__)
    expected = public_data.read_csv(Path(__file__).with_name("paper_values_a2.csv"), keep_default_na=False)
    result = check(expected, args.output_dir)
    result.to_csv(args.output_dir / "check_a2.csv", index=False)
    print(result.groupby(["item", "status"], observed=True).size().rename("checks").to_csv())
    failed = result[result.status.ne("match")]
    if len(failed):
        print(failed.to_csv(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
