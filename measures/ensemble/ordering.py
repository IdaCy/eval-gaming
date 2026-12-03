"""Preserve the recorded task and group order after public ID mapping."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from papers.measuring_gaming.lib.public_data import _key, read_parquet, ordered_sorted


def pair_key(pair):
    return pair[0], _key(pair[1])
