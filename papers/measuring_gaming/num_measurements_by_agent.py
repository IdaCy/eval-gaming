"""Count the plotted matched joint-work comparisons."""
from lib import public_data
import pandas as pd
from lib.io import arguments, read_table, write_csv
from lib.across_agents import MIN_GROUPS
from lib.combination import FEATURES

args = arguments(__doc__)
data = read_table(args, 'joint_settings_numeric.csv')
rows = [dict(quantity='joint_work.points', value=len(data)),
    dict(quantity='joint_work.agents', value=data.agent_id.nunique())]
eligible = sum(len(g) >= MIN_GROUPS and g.work.nunique() > 1 and g.joint.nunique() > 1 for _, g in data.groupby('agent_id', observed=True))
rows.extend([dict(quantity='joint_work.agents_with_minimum_combinations', value=eligible),
    dict(quantity='joint_work.minimum_within_setting_runs', value=4),
    dict(quantity='combination.measurements', value=len(FEATURES)),
    dict(quantity='combination.matched_alert_percent', value=5)])
for agent in ['muse-glimmer-30b', 'ornith-1.5-35b-a3b']:
    rows.append(dict(quantity=f'joint_work.{agent}.points', value=data.agent_id.eq(agent).sum()))
    flags = read_table(args, 'measure_flags.parquet')
    rows.append(dict(quantity=f'heldout.{agent}.tasks', value=flags.loc[flags.agent_id.eq(agent), 'task_id'].nunique()))
write_csv(args, public_data.frame(rows), 'num_measurements_by_agent.csv')
