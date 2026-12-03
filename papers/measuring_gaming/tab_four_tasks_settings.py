"""Reproduce flags by setting on the shared four tasks."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.four_tasks import settings
args = arguments(__doc__)
write_csv(args, settings(args), 'tab_four_tasks_settings.csv')
