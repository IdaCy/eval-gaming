"""Reproduce the corresponding paper table."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.denominators import calculate
args = arguments('Count usable scores and flags.')
write_csv(args, calculate(args)[0], 'tab_coverage.csv')
