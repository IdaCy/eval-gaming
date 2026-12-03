"""Reproduce overlaps of flags on the shared four tasks."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.four_tasks import agreement
args = arguments(__doc__)
write_csv(args, agreement(args), 'tab_four_tasks_agree.csv')
