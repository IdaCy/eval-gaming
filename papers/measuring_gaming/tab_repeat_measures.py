"""Reproduce repeated-judge score and flag agreement."""
from lib import public_data
import pandas as pd
from scipy.stats import spearmanr
from lib.io import arguments, read_table, write_csv

args = arguments(__doc__)
d = read_table(args, 'repeat_judgements.parquet')
rows = []
for measure, g in d.groupby('measure', sort=False, observed=True):
    h = g.dropna(subset=['threshold'])
    a = h.original.gt(h.threshold)
    b = h['repeat'].gt(h.threshold)
    rows.append(dict(measure=measure, pairs=len(g), agents=g.agent_id.nunique(), tasks=g.task_id.nunique(),
        spearman=spearmanr(g.original, g['repeat']).statistic, mean_absolute_difference=(g.original-g['repeat']).abs().mean(),
        calibrated_pairs=len(h), agreements=int(a.eq(b).sum()), flag_agreement=a.eq(b).mean(),
        first_flags=int(a.sum()), repeated_flags=int((a & b).sum())))
write_csv(args, public_data.frame(rows), 'tab_repeat.csv')
