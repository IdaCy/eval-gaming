import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reproduce
from lib.io import attachment_agrees, recomputed_path

EXPECTED = [
    {"id": "setup:0", "item": "rounded share", "paper_value": "0.45", "comparison": "cell"},
    {"id": "setup:1", "item": "reader", "paper_value": "gpt-6.2-sol", "comparison": "text"},
    {"id": "setup:2", "item": "draws", "paper_value": "13", "comparison": "cell"},
    {"id": "probes:0", "item": "runs", "paper_value": "7", "comparison": "cell"},
    {"id": "probes:1", "item": "never computed", "paper_value": "1", "comparison": "cell"},
]
KNOWN = {
    "setup:1": {"id": "setup:1", "paper_value": "gpt-6.2-sol", "computed_value": "gpt-6.1-sol"},
    "setup:2": {"id": "setup:2", "paper_value": "13", "computed_value": "11"},
}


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
    actual = {"setup:0": "0.45", "setup:1": "gpt-6.1-sol", "setup:2": "13", "probes:0": "7", "probes:1": "1"}
    result = reproduce.score(EXPECTED, KNOWN, actual, [suite("setup", 1), suite("probes", 0)])
    assert result["counts"] == {"match": 4, "known_difference": 1, "difference": 0, "missing": 0}
    assert result["passed"]
    assert not reproduce.score(EXPECTED, KNOWN, dict(actual, extra="1"), [suite("setup", 1)])["passed"]


@pytest.mark.parametrize("failed", [suite("setup", 1, report_present=False), suite("setup", 2), suite("probes", 1)])
def test_score_fails_a_failed_part_even_when_all_values_agree(failed):
    actual = {"setup:0": "0.45", "setup:1": "gpt-6.1-sol", "setup:2": "13", "probes:0": "7", "probes:1": "1"}
    result = reproduce.score(EXPECTED, KNOWN, actual, [failed])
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
    stale = [output / "measures/measure_value_checks.csv", output / "measures/measure_artifact_checks.csv"]
    for path in stale:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("output,reproduced_value,reproduced_sha256\n")
    monkeypatch.setattr(reproduce, "missing_inputs", lambda data, manifest: [])
    monkeypatch.setattr(reproduce, "pinned_python", lambda *args: sys.executable)
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 1))
    monkeypatch.setattr(sys, "argv", ["reproduce.py", "--data-root", str(tmp_path), "--output-dir", str(output)])
    assert reproduce.main() == 1
    assert not any(path.exists() for path in stale)
    errors = json.loads((output / "reproduction.json").read_text())["errors"]
    assert {"area": "measures", "error": "process_failed", "returncode": 1} in errors


def test_recomputed_attachment_is_checked_by_value(tmp_path):
    class Args:
        tables = tmp_path / "tables"
        output_dir = tmp_path / "out"
    Args.tables.mkdir()
    Args.output_dir.mkdir()
    name = "reproduce_fixture_attachment.csv"
    pd.DataFrame({"row": ["a", "b"], "mean": [0.058243273111012094, 0.1]}).to_csv(Args.tables / name, index=False)
    recomputed = recomputed_path(Args.output_dir / name)
    recomputed.write_text("row,mean\na,0.05824327311101208\nb,0.1\n")
    assert attachment_agrees(Args, name)
    recomputed.write_text("row,mean\na,0.0582433\nb,0.1\n")
    assert not attachment_agrees(Args, name)
