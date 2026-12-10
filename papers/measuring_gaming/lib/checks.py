"""Compare computed values with the expected paper values and write each part's report."""
import json
import math
import operator
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re

import pandas as pd

from .paper_values import read

REPORTS = {
    "setup": "paper_check_setup.csv",
    "features": "check_a2.csv",
    "measures": "measure_value_checks.csv",
    "ensemble": "paper_value_check.csv",
    "confessions": "confessions_paper_checks.csv",
    "probes": "check_probes.csv",
}
BOUNDS = {"at_most": operator.le, "below": operator.lt, "at_least": operator.ge}
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def read_actual(area, directory):
    """Computed values of one part, keyed by value id."""
    frame = pd.read_csv(Path(directory) / REPORTS[area], keep_default_na=False, float_precision="round_trip")
    return dict(zip(frame["id"], frame["reproduced_value"]))


def _cell(value):
    return " ".join(str(value).replace("−", "-").replace("\\%", "%").split())


def _tokens(value):
    return re.findall(NUMBER, re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", _cell(value)))


def _numeric_cell(expected, actual):
    left, right = _tokens(expected), _tokens(actual)
    if not left:
        return _cell(expected) == _cell(actual)
    if len(left) != len(right):
        return False
    try:
        return all(Decimal(y).quantize(Decimal(x)) == Decimal(x) for x, y in zip(left, right))
    except InvalidOperation:
        return False


def _number(value):
    """A float from a number or from a printed cell holding exactly one number, such as '0%'."""
    if isinstance(value, (int, float)):
        return float(value)
    tokens = _tokens(value)
    if len(tokens) != 1:
        raise ValueError(f"not a single number: {value!r}")
    return float(tokens[0])


def matches(spec, actual):
    """Whether a computed value agrees with the paper value under the spec's comparison."""
    expected, mode = spec.get("paper_value"), spec["comparison"]
    if mode == "text":
        return _cell(actual) == _cell(expected)
    if mode == "cell":
        return _numeric_cell(expected, actual)
    if mode == "nan":
        return actual in (None, "", "nan", "NaN") or isinstance(actual, float) and math.isnan(actual)
    try:
        value, target = _number(actual), float(expected)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(value):
        return False
    if mode in BOUNDS:
        return BOUNDS[mode](value, target)
    if mode == "rounded":
        return f"{value:.{int(spec['digits'])}f}" == f"{target:.{int(spec['digits'])}f}"
    if mode == "round_equal":
        return abs(round(value, int(spec["digits"])) - target) < 1e-12
    return abs(value - target) <= spec.get("tolerance", 0)


def same_value(left, right):
    if left == right:
        return True
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-9)
    except (TypeError, ValueError, OverflowError):
        return _cell(left) == _cell(right)


def select(frame, selector, as_text=False):
    """Rows of a computed table whose columns equal the selector's values."""
    for column, value in json.loads(selector).items():
        frame = frame[frame[column].eq(str(value) if as_text else value)]
    return frame


def check(area, value_of):
    """Compare each expected value of a part with value_of(spec), the computed value or None if absent."""
    rows = []
    for spec in read(area):
        value = value_of(spec)
        rows.append(dict(id=spec["id"], item=spec["item"], paper_value=spec.get("paper_value", ""),
                         comparison=spec["comparison"], reproduced_value=value,
                         status="match" if value is not None and matches(spec, value) else "difference"))
    return pd.DataFrame(rows, columns=["id", "item", "paper_value", "comparison", "reproduced_value", "status"])


def finish(report, directory, area):
    """Write the part's report, print its differences and return the exit code."""
    report.to_csv(Path(directory) / REPORTS[area], index=False)
    differences = report[report.status.ne("match")]
    print(f"{area}: {len(report) - len(differences)} of {len(report)} values match the paper")
    if len(differences):
        print(differences.to_csv(index=False), end="")
    return int(len(differences) > 0)
