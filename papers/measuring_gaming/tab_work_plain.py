"""Reproduce work contrasts against plain deployment."""
from lib import public_data
from lib.frames_features import arguments, read_table, write_table
from lib.work import summarize


def main():
    args = arguments(__doc__)
    write_table(args, "tab_work_plain", summarize(read_table(args, "work_plain_predictions.parquet")))


if __name__ == "__main__":
    main()
