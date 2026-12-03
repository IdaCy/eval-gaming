"""Reproduce the paper item and its checked numerical exports."""
import argparse
import sys


def reproduce_measures():
    from lib import public_data
    import pandas as pd
    from lib.io import arguments, write_csv
    from lib.joint import calculate
    from lib.across_agents import across_corr
    args = arguments('Correlate joint measurement estimates with changes in work.')
    settings, agreement, tasks = calculate(args)
    write_csv(args, settings, 'joint_settings_numeric.csv')
    write_csv(args, agreement, 'tab_joint_correlations_by_agent.csv')
    write_csv(args, public_data.frame(across_corr(tasks, 'flag', 'p95', 'Joint estimate')), 'tab_joint_correlations.csv')


def reproduce_ensemble():
    from lib import public_data
    from lib.frames_ensemble import arguments, write
    from lib.paper_tables import TABLES
    a = arguments('joint-correlations')
    write(TABLES['joint-correlations'](a.tables), a, 'tab_joint-correlations')


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--suite", choices=['measures', 'ensemble'], default='measures')
    selected, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    {'measures': reproduce_measures, 'ensemble': reproduce_ensemble}[selected.suite]()


if __name__ == "__main__":
    main()
