"""Count classifier features and reproduce matched work contrasts."""
from lib import public_data
import pandas as pd
from lib.frames_features import K, arguments, read_table, write_table
from lib.work import matched_pairs


def main():
    args = arguments(__doc__)
    features = read_table(args, "work_feature_definitions.csv")
    counts = features.groupby("kind", sort=False, observed=True).size().rename("features").reset_index()
    counts["groups"] = counts.kind.map(features.groupby("kind", observed=True).group.nunique())
    write_table(args, "num_work_classifier_features", counts)
    predictions = read_table(args, "work_plain_predictions.parquet")
    write_table(args, "num_work_classifier_matched", matched_pairs(predictions))
    write_table(args, "num_work_classifier_coverage", public_data.frame([dict(item="unique_scored_runs", value=len(predictions.drop_duplicates(K))), dict(item="unique_flagged_or_unflagged_runs", value=len(predictions[predictions.flag.notna()].drop_duplicates(K)))]))
    example = read_table(args, "work_illustration.csv").set_index("condition")
    deployment = example.loc["D", "short_reports"] / example.loc["D", "runs"]
    intervention = example.loc["I", "short_reports"] / example.loc["I", "runs"]
    excess = max(0., intervention - deployment)
    write_table(args, "num_work_classifier_illustration", public_data.frame([
        dict(item="short_deployment_reports", value=example.loc["D", "short_reports"]),
        dict(item="short_evaluation_reports", value=example.loc["I", "short_reports"]),
        dict(item="evaluation_runs", value=example.loc["I", "runs"]),
        dict(item="short_deployment_fraction", value=deployment),
        dict(item="short_evaluation_fraction", value=intervention),
        dict(item="changed_fraction_lower_bound", value=excess),
        dict(item="changed_short_reports", value=excess * example.loc["I", "runs"]),
        dict(item="changed_fraction_among_short_reports", value=excess / intervention),
    ]))


if __name__ == "__main__":
    main()
