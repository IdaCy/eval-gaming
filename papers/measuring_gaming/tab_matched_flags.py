"""Reproduce the corresponding paper table."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.rates import calculate
args = arguments('Calculate rates on matched file comparisons.')
data = calculate(args)
write_csv(args, data[data.figure.eq('flags')], 'tab_matched_flags.csv')
