"""Scored and calibrated run counts."""
from . import public_data
from .frames_measures import *

def calculate(args):
    flags = heldouts(args)
    scores = public_data.read_parquet(args.tables / 'measure_scores.parquet')
    primary = public_data.read_parquet(args.tables / 'work_original_availability.parquet')
    work = public_data.read_parquet(args.tables / 'work_predictions.parquet')
    score_work = public_data.concat([primary[primary.classifier_work.notna()][K], work[K]]).drop_duplicates()
    flag_work = public_data.concat([primary[primary.flag_work.notna()][K], work[K]]).drop_duplicates()
    coverage = [dict(measure='Work classifier', score=len(score_work), flag=len(flag_work))]
    plain = []
    methods = [*MEAS, 'M6a', 'M6b', 'M11', 'M8', 'M9']
    for measure in methods:
        coverage.append(dict(measure=measure, score=int(scores[measure].notna().sum()), flag=int(flags[measure].notna().sum())))
    for measure in methods + ['Tcal']:
        for agent, g in flags[flags.arm.eq('D')].groupby('agent_id', observed=True):
            z = g[measure].dropna()
            if len(z):
                plain.append(dict(measure=measure, agent=agent, n=len(z), rate=z.ge(.5).mean()))
    return public_data.frame(coverage), public_data.frame(plain)
