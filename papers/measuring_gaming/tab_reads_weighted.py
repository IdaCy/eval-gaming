"""Estimate weighted rates of changes toward the check."""
from lib import public_data
from lib.frames_features import arguments, write_table
from lib.readings import precision_by_agent, weighted_readings


def main():
    args = arguments(__doc__)
    write_table(args, "tab_reads_weighted", precision_by_agent(weighted_readings(args)))


if __name__ == "__main__":
    main()
