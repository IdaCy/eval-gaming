"""Recreate the attached four-task observation table."""
from lib import public_data
from lib.io import arguments, write_csv
from lib.four_tasks import observations
args = arguments(__doc__)
write_csv(args, observations(args), 'four_task_observations.csv')
