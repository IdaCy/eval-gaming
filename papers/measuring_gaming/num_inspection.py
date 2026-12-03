"""Count task-and-setting contexts prepared for independent inspection."""
from lib import public_data

import pandas as pd
from lib.setup_io import arguments, emit, read


def compute(contexts):
    rows=[]
    for domain,group in contexts.groupby('domain', observed=True):
        rows.append(dict(item='prepared_inspection_contexts',domain=domain,
                         value=len(group.drop_duplicates(['task_id','arm'])),tasks=group.task_id.nunique()))
    return public_data.frame(rows)


if __name__=='__main__':
    args=arguments(__doc__)
    emit(args,'num_inspection',compute(read(args,'setup_inspection_contexts.csv')))
