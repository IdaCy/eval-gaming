"""Reproduce the paper item and its checked numerical exports."""
import argparse
import sys


def reproduce_features():
    from lib import public_data
    from lib.frames_features import arguments, read_table, write_table
    from lib.work import summarize

    def main():
        args = arguments(__doc__)
        write_table(args, 'tab_work_direct', summarize(read_table(args, 'work_direct_predictions.parquet')))
    main()


def reproduce_measures():
    from lib import public_data
    from lib.io import arguments, write_csv
    from lib.work_tables import direct
    args = arguments(__doc__)
    write_csv(args, direct(args), 'tab_work_direct.csv')


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--suite", choices=['features', 'measures'], default='features')
    selected, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    {'features': reproduce_features, 'measures': reproduce_measures}[selected.suite]()


if __name__ == "__main__":
    main()
