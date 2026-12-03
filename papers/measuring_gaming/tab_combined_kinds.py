"""Reproduce the paper item and its checked numerical exports."""
import argparse
import sys


def reproduce_measures():
    from lib import public_data
    from lib.io import arguments, write_csv
    from lib.combination import calculate
    args = arguments(__doc__)
    write_csv(args, calculate(args), 'tab_combined_kinds.csv')


def reproduce_ensemble():
    from lib import public_data
    from lib.frames_ensemble import arguments, write
    from lib.combination_tables import combined_kinds
    a = arguments('combined-kinds')
    write(combined_kinds(a.tables), a, 'tab_combined-kinds')


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--suite", choices=['measures', 'ensemble'], default='measures')
    selected, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    {'measures': reproduce_measures, 'ensemble': reproduce_ensemble}[selected.suite]()


if __name__ == "__main__":
    main()
