import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import checks, paper_values

HERE = Path(__file__).resolve().parents[1]
FIELDS = ["id", "item", "output", "selector", "column", "paper_value", "comparison", "digits", "tolerance"]


def write_values(folder, area, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{area}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def value(key, paper_value="1", comparison="number", **extra):
    return dict(id=key, item="line 1", output="out.csv", selector="{}", column="value", paper_value=paper_value,
                comparison=comparison, **extra)


def test_a_missing_values_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        paper_values.read("probes", tmp_path)


def test_a_duplicate_id_is_an_error(tmp_path):
    write_values(tmp_path, "probes", [value("probes:0"), value("probes:0", "2")])
    with pytest.raises(ValueError, match="duplicate id probes:0"):
        paper_values.read("probes", tmp_path)


def test_an_id_of_another_part_is_an_error(tmp_path):
    write_values(tmp_path, "probes", [value("setup:0")])
    with pytest.raises(ValueError, match="does not belong to probes"):
        paper_values.read("probes", tmp_path)


def test_values_keep_an_empty_paper_value_and_parse_settings(tmp_path):
    write_values(tmp_path, "ensemble", [value("ensemble:0", "", "cell"), value("ensemble:1", "0.5", "rounded", digits="1")])
    first, second = paper_values.read("ensemble", tmp_path)
    assert first["paper_value"] == "" and "digits" not in first
    assert second["digits"] == 1.0


def test_the_released_values_load_and_every_listed_difference_names_an_expected_value():
    expected = {row["id"]: row for row in paper_values.read_all()}
    known = json.loads((HERE / "known_differences.json").read_text())["values"]
    assert known
    for entry in known:
        assert checks.same_value(expected[entry["id"]]["paper_value"], entry["paper_value"])
        assert not checks.matches(expected[entry["id"]], entry["computed_value"])
        assert entry["reason"].strip()


@pytest.mark.parametrize("comparison,paper,computed,agrees", [
    ("at_most", "0.01", 0.01, True),
    ("at_most", "0.01", 0.010008734516863821, False),
    ("at_most", "1e-14", 0.0, True),
    ("below", "1", "0%", True),
    ("below", "1", 0.2469, True),
    ("below", "1", 1.0, False),
    ("below", "1", "1%", False),
    ("at_least", "200", 200, True),
    ("at_least", "200", 199.9, False),
    ("at_most", "0.01", float("nan"), False),
    ("at_most", "0.01", "0.01 [0.00, 0.02]", False),
])
def test_bounds_compare_as_stated(comparison, paper, computed, agrees):
    assert checks.matches({"paper_value": paper, "comparison": comparison}, computed) is agrees


@pytest.mark.parametrize("paper,computed,agrees", [
    ("76 [52, 91]", "76.2 [51.6, 91.0]", True),
    ("76 [52, 91]", "76 [51, 91]", False),
    ("2,627", 2627.2, True),
    ("99.6%", "100%", False),
])
def test_printed_cells_agree_to_the_printed_precision(paper, computed, agrees):
    assert checks.matches({"paper_value": paper, "comparison": "cell"}, computed) is agrees


def test_check_reports_every_expected_value_by_id(tmp_path, monkeypatch):
    write_values(tmp_path, "probes", [value("probes:0", "3", tolerance="0.5"), value("probes:1", "3", tolerance="0.5")])
    monkeypatch.setattr(checks, "read", lambda area: paper_values.read(area, tmp_path))
    report = checks.check("probes", lambda spec: 3.2 if spec["id"] == "probes:0" else None)
    assert report.set_index("id").status.to_dict() == {"probes:0": "match", "probes:1": "difference"}
    assert checks.finish(report, tmp_path, "probes") == 1
    actual = checks.read_actual("probes", tmp_path)
    assert set(actual) == {"probes:0", "probes:1"}
    assert checks.same_value(actual["probes:0"], 3.2) and actual["probes:1"] == ""
