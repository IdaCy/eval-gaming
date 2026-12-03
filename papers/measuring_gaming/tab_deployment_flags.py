"""Reproduce the corresponding paper table."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.denominators import calculate
args = arguments('Calculate deployment flag rates by agent.')
write_csv(args, calculate(args)[1], 'tab_deployment_flags.csv')
