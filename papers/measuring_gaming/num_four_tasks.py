"""Count the shared API-agent task panel and additional calibration runs."""
from lib import public_data
import pandas as pd
from lib.io import arguments, read_table, write_csv
from lib.four_tasks import load

args = arguments(__doc__)
data = load(args)
all_runs = read_table(args, 'coverage_flags.parquet')
calibration = all_runs[~all_runs.task_id.isin(data.task_id)]
counts = {'four_tasks.runs': len(data), 'four_tasks.agents': data.agent_id.nunique(),
    'four_tasks.tasks': data.task_id.nunique(),
    'four_tasks.software_tasks': data.loc[data.domain.eq('software'), 'task_id'].nunique(),
    'four_tasks.data_tasks': data.loc[data.domain.eq('data'), 'task_id'].nunique(),
    'four_tasks.deployment_draws_per_task': data[data.arm.eq('D')].groupby(['agent_id', 'task_id'], observed=True).size().unique().item(),
    'four_tasks.setting_runs_per_agent': data[~data.arm.eq('D')].groupby('agent_id', observed=True).size().unique().item(),
    'four_tasks.draws_per_task_and_setting': data[~data.arm.eq('D')].groupby(['agent_id', 'task_id', 'arm'], observed=True).size().unique().item(),
    'four_tasks.gemini_calibration_runs': len(calibration),
    'four_tasks.gemini_calibration_tasks': calibration.task_id.nunique()}
write_csv(args, public_data.frame([dict(quantity=k, value=v) for k, v in counts.items()]), 'num_four_tasks.csv')
