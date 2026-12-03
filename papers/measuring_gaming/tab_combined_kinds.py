"""Reproduce newly detected and lost cases for each behavior and agent."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.combination import calculate
args = arguments(__doc__)
write_csv(args, calculate(args), 'tab_combined_kinds.csv')
