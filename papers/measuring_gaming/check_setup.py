"""Compare reproduced setup values with the paper's tables and numerical claims."""
from lib import public_data

import json
import math
import pandas as pd
from lib.setup_io import arguments, read


def compare(args, expected):
    cached, rows = {}, []
    for check in expected.to_dict('records'):
        name = check['file']
        if name not in cached:
            cached[name] = public_data.read_csv(args.output / name, dtype=str, keep_default_na=False)
        selected = cached[name]
        for column, value in json.loads(check['selector']).items():
            selected = selected[selected[column].eq(str(value))]
        actual, matched = None, False
        if len(selected) == 1:
            actual = selected[check['column']].iloc[0]
            wanted, mode = str(check['paper_value']), check['comparison']
            try:
                if mode == 'text':
                    matched = actual == wanted
                elif mode == 'rounded':
                    digits = int(check['digits'])
                    matched = f'{float(actual):.{digits}f}' == f'{float(wanted):.{digits}f}'
                elif mode == 'close':
                    matched = math.isclose(float(actual), float(wanted), rel_tol=0, abs_tol=1e-10)
                elif mode == 'at_least':
                    matched = float(actual) >= float(wanted)
                else:
                    matched = float(actual) == float(wanted)
            except (TypeError, ValueError):
                matched = False
        rows.append(dict(**check, reproduced_value=actual, selected_rows=len(selected),
                         status='matched' if matched else 'mismatch'))
    return public_data.frame(rows)


if __name__ == '__main__':
    args = arguments(__doc__)
    report = compare(args, read(args, 'setup_paper_values.csv'))
    report.to_csv(args.output / 'paper_check_setup.csv', index=False)
    print(report.status.value_counts().to_string())
    failures = report[report.status.ne('matched')]
    if len(failures):
        print(failures[['paper_item','file','selector','column','paper_value','reproduced_value','selected_rows']].to_csv(index=False), end='')
    raise SystemExit(int(len(failures) > 0))
