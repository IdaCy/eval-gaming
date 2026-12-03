"""Reproduce work differences from plain deployment."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.work_tables import plain
args = arguments(__doc__)
write_csv(args, plain(args), 'tab_work_plain.csv')
