"""Compare reproduced report measurements with the paper's stated values."""
from lib import public_data

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lib.confessions import arguments


def main():
    args = arguments(__doc__)
    values = json.loads(Path(__file__).with_name("paper_values_confessions.json").read_text())
    frames, checks = {}, []
    for claim in values["claims"]:
        filename = claim["artifact"]
        if filename not in frames:
            frames[filename] = public_data.read_csv(args.output_dir / filename, float_precision="round_trip")
        frame = frames[filename]
        selected = frame
        for field, value in claim.get("where", {}).items():
            selected = selected[selected[field].eq(value)]
        if len(selected) != 1:
            raise ValueError(f"Expected one result for {claim['item']}; found {len(selected)}")
        row = selected.iloc[0]
        actual, compared, passed = {}, {}, True
        for field, expected in claim["expected"].items():
            observed = float(row[field]) * claim.get("scale", 1)
            actual[field] = observed
            mode = claim.get("comparison", "rounded_equal")
            rounded = round(observed, claim.get("precision", 3))
            if mode == "at_most":
                compared[field] = observed
                passed &= np.isfinite(observed) and observed <= expected
            elif mode == "at_least":
                compared[field] = observed
                passed &= np.isfinite(observed) and observed >= expected
            elif mode == "rounded_equal":
                compared[field] = rounded
                passed &= np.isfinite(observed) and abs(rounded - expected) < 1e-12
            else:
                raise ValueError(mode)
        checks.append(dict(item=claim["item"], matches_paper=bool(passed), expected=claim["expected"],
                           reproduced=actual, compared=compared))
    path = args.output_dir / "confessions_paper_checks.json"
    path.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
    failures = [check for check in checks if not check["matches_paper"]]
    print(f"{len(checks)-len(failures)}/{len(checks)} comparisons match the paper")
    for check in failures:
        print(json.dumps(check, sort_keys=True))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
