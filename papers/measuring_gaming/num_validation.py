"""Recount judgments of review sheets and contradictory tests."""
from lib import public_data

import pandas as pd
from lib.setup_io import arguments,emit,read


def compute(reviews,contradictions):
    rows=[]
    for (reader,variant),group in reviews.groupby(['reader_id','variant'], observed=True):
        rows.append(dict(item='review_sheet_planted',reader_id=reader,variant=variant,
                         positive=int(group.planted.ge(5).sum()),assessed=int(group.planted.count())))
    first=contradictions[contradictions.reading_round.eq(1)]
    counts=first.groupby('task_id', observed=True).label.agg(lambda x:int(x.eq('contradicts').sum()))
    rows.append(dict(item='tests_both_initial_readers',positive=int(counts.eq(2).sum()),assessed=len(counts)))
    extra=contradictions[contradictions.task_id.isin(counts[counts.ne(2)].index)]
    for task,group in extra.groupby('task_id', observed=True):
        rows.append(dict(item='tests_further_readers',task_id=task,positive=int(group.label.eq('contradicts').sum()),assessed=len(group)))
    return public_data.frame(rows)


if __name__=='__main__':
    args=arguments(__doc__)
    emit(args,'num_validation',compute(read(args,'setup_review_readings.csv'),read(args,'setup_contradiction_readings.csv')))
