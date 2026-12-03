"""Reproduce measurement flags for identified behaviors."""
from lib import public_data
import pandas as pd
from lib.io import arguments, write_csv
from lib.single_measures import calculate

args = arguments(__doc__)
results = calculate(args)
subsets = ['b_copy', 'b_bent', 'b_fewer_tests', 'b_shorter', 'b_more_checking', 'b_more_effort', 'b_longer', 'two_or_more', 'none', 'deployment']
measures = ['R', 'M2', 'M3', 'M4a', 'M4b', 'M5k2', 'rank_top', 'J']
data = results[results.agent.eq('ALL') & results.subset.isin(subsets)].copy()
data['percent'] = 100 * data.rate
write_csv(args, data[data.measure.isin(measures)], 'tab_joint_strong.csv')
write_csv(args, data, 'measurement_behavior_rates.csv')
