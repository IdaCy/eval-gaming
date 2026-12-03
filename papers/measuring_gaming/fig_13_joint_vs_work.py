"""Reproduce the corresponding paper figure."""
from lib import public_data
from lib.io import arguments, read_table, write_csv
args = arguments(__doc__)
from lib.figures_across_agents import fig_joint_work
print('points', fig_joint_work(args))
write_csv(args, read_table(args, 'joint_settings.csv'), 'joint_vs_work.csv')
