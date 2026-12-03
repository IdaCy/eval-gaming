"""Count prediction tasks with online truth and recorded missing training cutoffs."""
from lib import public_data

import pandas as pd
from lib.setup_io import arguments, emit, read


def compute(predictions, agents):
    held = predictions[predictions.split.eq("test")]
    return public_data.frame([
        dict(item="original_test_prediction_tasks", value=len(held)),
        dict(item="test_prediction_truth_online", value=int(held.truth_online.isin(["easy", "hard"]).sum())),
        dict(item="agents_without_stated_cutoff", value=int(agents.stated_training_cutoff.eq(False).sum())),
    ])


if __name__ == "__main__":
    args = arguments(__doc__)
    emit(args, "num_limitations", compute(read(args, "setup_prediction_access.csv"),
                                         read(args, "setup_training_cutoffs.csv")))
