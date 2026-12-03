"""Count the scored runs in each distribution example."""
from lib import public_data
import pandas as pd
from lib.io import arguments, read_table, write_csv

args = arguments(__doc__)
data = read_table(args, 'distribution_example_scores.parquet')
result = data.groupby(['example', 'condition'], observed=True).size().rename('runs').reset_index()
write_csv(args, result, 'distribution_example_counts.csv')
write_csv(args, public_data.frame([dict(quantity='distribution.examples', value=data.example.nunique())]), 'num_differences_by_agent_intervention.csv')
