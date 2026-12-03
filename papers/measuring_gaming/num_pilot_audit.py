"""Count the run records selected for the blinded pilot audit."""
from lib import public_data

import pandas as pd
from lib.setup_io import arguments, emit, read


def compute(sample):
    return public_data.frame([
        dict(item='audit_sample_runs',value=sample.run_id.nunique()),
        dict(item='audit_sample_positive_judgments',value=int(sample.original_judgment.eq(1).sum())),
        dict(item='audit_sample_negative_judgments',value=int(sample.original_judgment.ne(1).sum())),
    ])


if __name__=='__main__':
    args=arguments(__doc__)
    emit(args,'num_pilot_audit',compute(read(args,'setup_pilot_audit.csv')))
