"""Reproduce the corresponding paper figure."""
from lib import public_data
from lib.io import arguments, read_table, write_csv
args = arguments(__doc__)
from lib.figures_across_agents import fig_flags
fig_flags(args)
d = read_table(args, 'means_across_agents.csv')
write_csv(args, d[d.figure.eq('flags') & d.rule.eq('min_tasks')], 'flags_by_measurement.csv')
