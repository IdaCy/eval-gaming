"""Recreate the attached joint-work points with their original figure identifier."""
from lib import public_data
import csv
from lib.io import arguments, read_table
from lib.frames_measures import NAMES
from lib.joint import calculate

args = arguments(__doc__)
d = calculate(args)[0]
labels = read_table(args, 'joint_setting_labels.csv').set_index(['setting', 'stratum'])
agents = {**NAMES, 'gemini-4-hydrogen': 'Gemini 4 Hydrogen'}
header = ['Appendix figure', 'Agent', 'Setting', 'Task domain', 'Tasks',
    'Change in share above work cutoff (percentage points)', 'Change in mean joint probability (percentage points)']
with (args.output_dir / 'joint_settings.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.writer(handle)
    writer.writerow(header)
    for r in d.itertuples():
        lab = labels.loc[(r.setting, r.stratum)]
        writer.writerow([15, agents[r.agent_id], lab.setting_label, lab.domain_label, r.tasks, f'{100*r.work:.5f}', f'{100*r.joint:.5f}'])
print((args.output_dir / 'joint_settings.csv').read_text(), end='')
