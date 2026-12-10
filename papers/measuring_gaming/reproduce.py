"""Reproduce every paper analysis and check its reported values."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from lib.checks import REPORTS, matches, read_actual, same_value
from lib.paper_values import read_all

SUITES = {
    "setup": ("reproduce_setup.py", "--output", "--config"),
    "features": ("reproduce_a2.py", "--output-dir", "--config"),
    "measures": ("reproduce_measures.py", "--output-dir", "--config"),
    "ensemble": ("reproduce_ensemble.py", "--output-dir", "--release-config"),
    "confessions": ("reproduce_confessions.py", "--output-dir", "--config"),
    "probes": ("reproduce_probes.py", "--output-dir", "--config"),
}


def pinned_python(requirements, directory):
    digest = hashlib.sha256(requirements.read_bytes()).hexdigest()
    receipt = directory / "requirements.sha256"
    executable = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not executable.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(directory)], check=True)
    if not receipt.is_file() or receipt.read_text().strip() != digest:
        with (directory / "install.log").open("w") as log:
            subprocess.run([str(executable), "-m", "pip", "install", "-r", str(requirements)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        receipt.write_text(digest + "\n")
    return str(executable)


def missing_inputs(data, manifest):
    """Default download files that are absent from the data folder or have another size."""
    return [record["path"] for record in manifest["files"] if not record.get("bulk", False)
            and not ((data / record["path"]).is_file() and (data / record["path"]).stat().st_size == record["bytes"])]


def score(expected, known, actual, suites, errors=()):
    """Compare computed values with the paper and decide whether the reproduction passed."""
    rows = []
    for spec in expected:
        key = spec["id"]
        value = actual.get(key)
        status = "missing"
        if key in actual:
            if matches(spec, value):
                status = "match"
            elif key in known and same_value(spec["paper_value"], known[key]["paper_value"]) and same_value(value, known[key]["computed_value"]):
                status = "known_difference"
            else:
                status = "difference"
        rows.append({"id": key, "item": spec["item"], "paper_value": spec["paper_value"], "computed_value": value, "status": status})
    extra = sorted(set(actual) - {spec["id"] for spec in expected})
    statuses = {row["id"]: row["status"] for row in rows}
    stale = sorted(key for key in known if statuses.get(key) != "known_difference")
    counts = {name: sum(row["status"] == name for row in rows) for name in ("match", "known_difference", "difference", "missing")}
    errors = list(errors)
    for suite in suites:
        # Each part writes its report last, so a part that stopped early has no report. A part
        # exits 1 when its own checks find values that differ from the paper, which then
        # show up in the statuses above.
        if suite["returncode"] not in (0, 1) or not suite["report_present"]:
            errors.append({"area": suite["area"], "error": "process_failed", "returncode": suite["returncode"]})
        elif suite["returncode"] == 1 and all(row["status"] == "match" for row in rows if row["id"].startswith(suite["area"] + ":")):
            errors.append({"area": suite["area"], "error": "unexplained_process_failure"})
    passed = not errors and not extra and not stale and not counts["difference"] and not counts["missing"]
    return {"passed": passed, "counts": counts, "suites": suites, "errors": errors, "unlisted_values": extra,
            "stale_known_differences": stale, "values": rows}


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("DATA_ROOT", "data")))
    parser.add_argument("--output-dir", type=Path, default=Path("out/measuring_gaming"))
    parser.add_argument("--config", type=Path, default=here.parents[1] / "release_config.json")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--figure-python", default=os.environ.get("FIGURE_PYTHON"))
    parser.add_argument("--measures-python", default=os.environ.get("MEASURES_PYTHON"))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    data = args.data_root.resolve()
    missing = missing_inputs(data, json.loads((here / "download_manifest.json").read_text()))
    if missing:
        print(f"error: {len(missing)} of the files download_data.py fetches are missing from {data} "
              f"or differ in size (first: {missing[0]}); download them or pass --data-root", file=sys.stderr)
        return 2
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    measures_python = args.measures_python or pinned_python(here / "requirements-measures.txt", output / ".venvs/measures")
    figure_python = args.figure_python or pinned_python(here / "requirements-figures.txt", output / ".venvs/figures")
    requirement_names = {'features': 'a2', **{area: area for area in SUITES if area != 'features'}}
    suite_python = {
        area: measures_python if area == 'measures' else pinned_python(
            here / ('requirements-' + requirement_names[area] + '.txt'), output / '.venvs' / area)
        for area in SUITES
    }
    config = args.config.resolve()
    expected = read_all()
    known = {entry["id"]: entry for entry in json.loads((here / "known_differences.json").read_text())["values"]}
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")

    def run(area):
        script, output_option, config_option = SUITES[area]
        destination = output / area
        destination.mkdir(parents=True, exist_ok=True)
        report = destination / REPORTS[area]
        report.unlink(missing_ok=True)
        executable = suite_python[area]
        command = [executable, "-B", str(here / script), "--data-root", str(data),
                   output_option, str(destination), config_option, str(config)]
        if area == "measures":
            command += ["--jobs", "3", "--figure-python", figure_python]
        with (output / (area + ".log")).open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        print(f"{area}: exit {result.returncode}", flush=True)
        return {"area": area, "returncode": result.returncode, "report_present": report.is_file()}

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        suites = list(pool.map(run, SUITES))
    actual, errors = {}, []
    for suite in suites:
        try:
            actual.update(read_actual(suite["area"], output / suite["area"]))
        except (OSError, ValueError, KeyError) as error:
            errors.append({"area": suite["area"], "error": type(error).__name__})
    result = score(expected, known, actual, suites, errors)
    (output / "reproduction.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], **result["counts"], "errors": len(result["errors"]),
                      "unlisted_values": len(result["unlisted_values"]),
                      "stale_known_differences": len(result["stale_known_differences"])}, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
