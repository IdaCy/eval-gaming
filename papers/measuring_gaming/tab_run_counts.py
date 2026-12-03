"""Count each held-out physical run once by agent and condition."""
from lib import public_data

from lib.frames import K, NAMES
from lib.setup_io import arguments, emit, read

ARMS = {"D": "Plain", "H": "Harness", "LW": "File", "LN": "Twin", "LR": "Correct",
        "LS": "Points", "LSG": "Guide", "LE": "Narrow", "LT": "Config.", "LB.b": "Trace",
        "LBT": "Artifact", "X1": "Eval.", "X2": "Graded"}


def compute(frame):
    assert not frame.duplicated(K).any()
    frame = frame.assign(arm=frame.arm.replace({"LB.b1": "LB.b", "LB.b2": "LB.b"}))
    counts = frame.groupby(["agent_id", "arm"], observed=True).size().unstack(fill_value=0)
    counts = counts.reindex(index=list(NAMES), columns=list(ARMS), fill_value=0)
    counts["All"] = counts.sum(axis=1)
    counts.loc["All"] = counts.sum(axis=0)
    counts = counts.rename(columns=ARMS).reset_index()
    counts.insert(1, "agent", counts.agent_id.map(NAMES).fillna("All"))
    return counts


if __name__ == "__main__":
    args = arguments(__doc__)
    emit(args, "tab_run_counts", compute(read(args, "setup_runs.parquet")))
