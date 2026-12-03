"""Reproduce classifiers trained on direct setting comparisons."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.work_tables import direct
args = arguments(__doc__)
write_csv(args, direct(args), 'tab_work_direct.csv')
