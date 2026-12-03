"""Count identical answers on matched repeated questions."""
from lib import public_data
import pandas as pd
from lib.frames_features import arguments, read_table, write_table


def calculate(pairs):
    rows = []
    for (measure, score), g in pairs.groupby(["measure_id", "score_name"], observed=True):
        rows.append(dict(measure=measure, score=score, units=len(g), exact=int(g["first"].eq(g.second).sum()), agreement=g["first"].eq(g.second).mean(), mean_absolute_difference=(g["first"] - g.second).abs().mean()))
    return public_data.frame(rows)


def main():
    args = arguments(__doc__)
    write_table(args, "num_repeatability", calculate(read_table(args, "repeat_asking_pairs.parquet")))


if __name__ == "__main__":
    main()
