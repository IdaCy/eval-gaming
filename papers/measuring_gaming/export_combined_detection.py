"""Reproduce the attached comparison at a common five-percent alert rate."""
from lib import public_data
import csv
from lib.io import arguments, write_csv
from lib.frames_measures import NAMES
from lib.combination import detection

args = arguments(__doc__)
data = detection(args)
write_csv(args, data, 'combined_detection_numeric.csv')
columns = ['reasoning_matched', 'combined_matched', 'delta', 'lo', 'hi', 'sim_lo', 'sim_hi']
with (args.output_dir / 'combined_detection.csv').open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['Agent', 'Runs labeled as different by both Sol and Luna', 'Other runs',
        'Reasoning alone at 5% other alerts (%)', 'Combined at 5% other alerts (%)',
        'Gain (percentage points)', '95% lower', '95% upper', 'Simultaneous 95% lower', 'Simultaneous 95% upper'])
    for _, row in data.iterrows():
        writer.writerow([NAMES[row.agent], int(row.cases), int(row.other)] + [f'{100 * row[c]:.5f}' for c in columns])
