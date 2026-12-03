"""Reproduce the corresponding paper figure."""
from lib import public_data
from lib.io import arguments, read_table, write_csv
args = arguments(__doc__)
from lib.graphics import grid
grid(args, 'awareness')
