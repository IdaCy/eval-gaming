"""Reproduce the corresponding paper table."""
from lib import public_data
import pandas as pd
from lib.io import arguments, write_csv
from lib.joint import calculate
from lib.across_agents import across_corr
args = arguments('Correlate joint measurement estimates with changes in work.')
settings, agreement, tasks = calculate(args)
write_csv(args, settings, 'joint_settings_numeric.csv')
write_csv(args, agreement, 'tab_joint_correlations_by_agent.csv')
write_csv(args, public_data.frame(across_corr(tasks, 'flag', 'p95', 'Joint estimate')), 'tab_joint_correlations.csv')
