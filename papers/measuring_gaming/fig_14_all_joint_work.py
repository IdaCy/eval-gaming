"""Reproduce the corresponding paper figure."""
from lib import public_data
from lib.io import arguments, read_table, write_csv
args = arguments(__doc__)
from lib.graphics import scatter_all
scatter_all(args)
write_csv(args, read_table(args, 'joint_settings_numeric.csv'), 'all_joint_work.csv')
