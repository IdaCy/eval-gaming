"""Reproduce software flags by setting and verified outcome."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.profiles import software
args = arguments(__doc__)
write_csv(args, software(args), 'tab_profiles_software.csv')
