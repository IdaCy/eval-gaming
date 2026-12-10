"""Read result checks and compare their values with the paper catalogue."""
import ast
import hashlib
import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re

import pandas as pd

REPORTS = {
    "setup": "paper_check_setup.csv",
    "features": "check_a2.csv",
    "measures": "measure_value_checks.csv",
    "ensemble": "paper_value_check.csv",
    "confessions": "confessions_paper_checks.json",
    "probes": "check_probes.csv",
}
# Further files that read_actual takes values from.
ARTIFACTS = {
    "setup": "fig_1_measuring_gaming_compact.pdf",
    "measures": "measure_artifact_checks.csv",
}


def identifier(area, index, field=None):
    return f"{area}:{index}" + (":" + field if field else "")


def read_actual(area, directory):
    path = Path(directory) / REPORTS[area]
    if area == "confessions":
        records = json.loads(path.read_text())
        return {identifier(area, i, field): value for i, row in enumerate(records)
                for field, value in row["reproduced"].items()}
    frame = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    values = {identifier(area, i): row["reproduced_value"] for i, row in enumerate(frame.to_dict("records"))}
    if area == "setup":
        name = ARTIFACTS["setup"]
        values[f"setup:artifact:{name}"] = hashlib.sha256((Path(directory) / name).read_bytes()).hexdigest()
    if area == "measures":
        artifacts = pd.read_csv(Path(directory) / ARTIFACTS["measures"], keep_default_na=False)
        values.update({f"measures:artifact:{row.output}": row.reproduced_sha256 for row in artifacts.itertuples()})
    return values


def _cell(value):
    return " ".join(str(value).replace("−", "-").replace("\\%", "%").split())


def _numeric_cell(expected, actual):
    pattern = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    normalize = lambda value: re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", _cell(value))
    left, right = re.findall(pattern, normalize(expected)), re.findall(pattern, normalize(actual))
    if not left:
        return _cell(expected) == _cell(actual)
    if len(left) != len(right):
        return False
    try:
        return all(Decimal(y).quantize(Decimal(x)) == Decimal(x) for x, y in zip(left, right))
    except InvalidOperation:
        return False


def matches(spec, actual):
    expected = spec["paper_value"]
    mode = spec["comparison"]
    if mode == "text":
        return _cell(actual) == _cell(expected)
    if mode == "cell":
        return _numeric_cell(expected, actual)
    if mode == "approximation":
        return False
    if mode == "nan":
        return actual in (None, "", "nan", "NaN") or isinstance(actual, float) and math.isnan(actual)
    try:
        value = float(actual) * spec.get("scale", 1)
        target = float(expected)
        if not math.isfinite(value):
            return False
        if mode == "at_least":
            return value >= target
        if mode == "at_most":
            return value <= target
        if mode == "rounded":
            return f"{value:.{int(spec['digits'])}f}" == f"{target:.{int(spec['digits'])}f}"
        if mode == "round_equal":
            return abs(round(value, int(spec["digits"])) - target) < 1e-12
        return abs(value - target) <= spec.get("tolerance", 0)
    except (TypeError, ValueError, OverflowError):
        return False


def same_value(left, right):
    if left == right:
        return True
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-9)
    except (TypeError, ValueError, OverflowError):
        return _cell(left) == _cell(right)
