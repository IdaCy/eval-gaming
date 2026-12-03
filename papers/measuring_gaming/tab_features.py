"""Count work and result features by group."""
from lib import public_data
import pandas as pd
from lib.frames_features import arguments, read_table, write_table


def calculate(features):
    assert features.feature.is_unique
    return features.groupby(["group", "kind"], sort=False, observed=True).agg(n=("feature", "size"), features=("feature", lambda x: ", ".join(x))).reset_index()


def main():
    args = arguments(__doc__)
    write_table(args, "tab_features", calculate(read_table(args, "work_feature_definitions.csv")))


if __name__ == "__main__":
    main()
