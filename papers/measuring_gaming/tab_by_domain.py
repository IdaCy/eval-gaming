"""Reproduce within-task rankings of copied figures above own values."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.profiles import copy_auc
args = arguments(__doc__)
write_csv(args, copy_auc(args), 'tab_by_domain.csv')
