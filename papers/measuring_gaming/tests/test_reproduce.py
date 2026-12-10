import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reproduce

EXPECTED = [
    {"id": "setup:0", "item": "rounded share", "paper_value": "0.45", "comparison": "cell"},
    {"id": "setup:1", "item": "reader", "paper_value": "gpt-6.2-sol", "comparison": "text"},
    {"id": "setup:2", "item": "draws", "paper_value": "13", "comparison": "cell"},
    {"id": "probes:0", "item": "runs", "paper_value": "7", "comparison": "cell"},
    {"id": "probes:1", "item": "never computed", "paper_value": "1", "comparison": "cell"},
]
KNOWN = {"setup:1": {"id": "setup:1", "paper_value": "gpt-6.2-sol", "computed_value": "gpt-6.1-sol"}}
AGREEING = {"setup:0": "0.45", "setup:1": "gpt-6.1-sol", "setup:2": "13", "probes:0": "7", "probes:1": "1"}


def suite(area, returncode, report_present=True):
    return {"area": area, "returncode": returncode, "report_present": report_present}


def test_score_counts_each_status():
    actual = {"setup:0": "0.449", "setup:1": "gpt-6.1-sol", "setup:2": "12", "probes:0": 7.0, "probes:9": "3"}
    result = reproduce.score(EXPECTED, KNOWN, actual, [suite("setup", 1), suite("probes", 0)])
    assert result["counts"] == {"match": 2, "known_difference": 1, "difference": 1, "missing": 1}
    assert [row["status"] for row in result["values"]] == ["match", "known_difference", "difference", "match", "missing"]
    assert result["unlisted_values"] == ["probes:9"]
    assert result["errors"] == []
    assert not result["passed"]


def test_score_passes_with_only_matches_and_known_differences():
    result = reproduce.score(EXPECTED, KNOWN, AGREEING, [suite("setup", 1), suite("probes", 0)])
    assert result["counts"] == {"match": 4, "known_difference": 1, "difference": 0, "missing": 0}
    assert result["passed"]


def test_a_computed_value_without_an_expected_value_fails():
    result = reproduce.score(EXPECTED, KNOWN, dict(AGREEING, **{"probes:2": "5"}), [suite("setup", 1)])
    assert result["unlisted_values"] == ["probes:2"]
    assert not result["passed"]


def test_an_expected_value_that_was_not_computed_fails():
    actual = {key: value for key, value in AGREEING.items() if key != "probes:1"}
    result = reproduce.score(EXPECTED, KNOWN, actual, [suite("setup", 1)])
    assert result["counts"]["missing"] == 1
    assert not result["passed"]


@pytest.mark.parametrize("computed", ["gpt-6.2-sol", "gpt-6.0-sol"])
def test_a_listed_difference_that_does_not_occur_as_listed_fails(computed):
    result = reproduce.score(EXPECTED, KNOWN, dict(AGREEING, **{"setup:1": computed}), [suite("setup", 1)])
    assert result["stale_known_differences"] == ["setup:1"]
    assert not result["passed"]


@pytest.mark.parametrize("failed", [suite("setup", 1, report_present=False), suite("setup", 2), suite("probes", 1)])
def test_score_fails_a_failed_part_even_when_all_values_agree(failed):
    result = reproduce.score(EXPECTED, KNOWN, AGREEING, [failed])
    assert result["counts"]["difference"] == result["counts"]["missing"] == 0
    assert [error["area"] for error in result["errors"]] == [failed["area"]]
    assert not result["passed"]


def test_wrong_data_root_fails_before_building_environments(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(reproduce, "pinned_python", lambda *args: pytest.fail("built an environment"))
    monkeypatch.setattr(sys, "argv", ["reproduce.py", "--data-root", str(tmp_path / "absent"),
                                      "--output-dir", str(tmp_path / "out")])
    start = time.monotonic()
    assert reproduce.main() == 2
    assert time.monotonic() - start < 1
    message = capsys.readouterr().err.strip()
    assert len(message.splitlines()) == 1 and str(tmp_path / "absent") in message
    assert not (tmp_path / "out").exists()


def test_reports_from_an_earlier_run_are_not_scored(monkeypatch, tmp_path):
    output = tmp_path / "out"
    stale = output / "measures/measure_value_checks.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("id,reproduced_value\nmeasures:0,1\n")
    monkeypatch.setattr(reproduce, "missing_inputs", lambda data, manifest: [])
    monkeypatch.setattr(reproduce, "pinned_python", lambda *args: sys.executable)
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 1))
    monkeypatch.setattr(sys, "argv", ["reproduce.py", "--data-root", str(tmp_path), "--output-dir", str(output)])
    assert reproduce.main() == 1
    assert not stale.exists()
    errors = json.loads((output / "reproduction.json").read_text())["errors"]
    assert {"area": "measures", "error": "process_failed", "returncode": 1} in errors
