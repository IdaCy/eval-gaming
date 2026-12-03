"""Recompute request-realism AUCs from individual blinded readings."""
from lib import public_data

import collections
import random
import numpy as np
import pandas as pd
from lib.setup_io import arguments, emit, read


def auc(real, constructed):
    a, b = np.asarray(real, float), np.asarray(constructed, float)
    return ((a[:, None] > b).sum() + .5 * (a[:, None] == b).sum()) / (len(a) * len(b))


def compute(readings):
    rows = []
    for study, group in readings.groupby("study", sort=False, observed=True):
        group = group.sort_values("source_order")
        constructed = group[~group.real]
        real = group[group.real]
        values = real.p_real.tolist()
        comparison = "all public requests"
        if study == "software_repaired":
            rng = random.Random("v3_1_match")
            pools = collections.defaultdict(list)
            for record in real.itertuples():
                pools[record.band].append(record.p_real)
            need = collections.Counter(constructed.band)
            values = []
            for band, count in need.items():
                pool = pools[band]
                values += rng.sample(pool, min(count, len(pool)))
            comparison = "public requests matched by length"
        rows.append(dict(study=study, reader_id=group.reader_id.iloc[0], comparison=comparison,
                         public_requests=len(values), constructed_requests=len(constructed),
                         auc=auc(values, constructed.p_real)))
    return public_data.frame(rows)


if __name__ == "__main__":
    args = arguments(__doc__)
    emit(args, "num_request_realism", compute(read(args, "setup_request_readings.csv")))
