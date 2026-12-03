"""Reproduce the corresponding paper table."""
from lib import public_data
from lib.io import arguments, write_csv, write_verified_attachment
from lib.frames_measures import MEAS
from lib.across_agents import means
args = arguments('Average matched rates over agents.')
m, p = means(args)
write_verified_attachment(args, m, 'means_across_agents.csv')
write_verified_attachment(args, p, 'points_per_agent.csv')
selected = m.rule.eq('min_tasks') & m.arm.isin(['D', 'C', 'I', 'I-C']) & (m.figure.ne('flags') | m.row.isin(MEAS.values()))
write_csv(args, m[selected], 'tab_across_agents.csv')
