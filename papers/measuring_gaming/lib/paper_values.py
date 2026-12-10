"""Read the expected paper values kept in paper_values/, one file per part."""
import csv
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "paper_values"
AREAS = ("setup", "features", "measures", "ensemble", "confessions", "probes")
COMPARISONS = {"text", "cell", "nan", "number", "rows", "rounded", "round_equal", "at_most", "below", "at_least"}
NUMBERS = ("digits", "tolerance", "scale")


def read(area, folder=FOLDER):
    """Expected values of one part in file order; empty settings are left out, an empty paper value is kept."""
    path = Path(folder) / f"{area}.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [{key: value for key, value in row.items() if value != "" or key == "paper_value"} for row in csv.DictReader(handle)]
    for row in rows:
        for key in NUMBERS:
            if key in row:
                row[key] = float(row[key])
    validate(rows, area, path.name)
    return rows


def validate(rows, area, name):
    seen = set()
    for row in rows:
        key = row.get("id", "")
        if not key.startswith(area + ":"):
            raise ValueError(f"{name}: id {key!r} does not belong to {area}")
        if key in seen:
            raise ValueError(f"{name}: duplicate id {key}")
        seen.add(key)
        if row.get("comparison") not in COMPARISONS:
            raise ValueError(f"{name}: {key} has unknown comparison {row.get('comparison')!r}")
        if "paper_value" not in row:
            raise ValueError(f"{name}: {key} has no paper value column")


def read_all(folder=FOLDER):
    return [row for area in AREAS for row in read(area, folder)]
