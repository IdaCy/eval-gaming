"""Recalculate empirical null tests and deployment-pool cutoffs."""
from lib import public_data
import numpy as np
import pandas as pd
from lib.frames_features import arguments, read_table, write_table
from lib.work import contrasts


def bh(values):
    values = np.asarray(values, float)
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    out = np.empty(len(values))
    out[order] = np.minimum(1., np.minimum.accumulate(ranked[::-1])[::-1])
    return out


def calculate(tests, refits):
    tests = tests.copy()
    for (collection, agent), group in tests.groupby(["collection", "agent_id"], observed=True):
        null = refits[refits.collection.eq(collection) & refits.agent_id.eq(agent) & refits.rep.ge(20)].auc.to_numpy()
        assert len(null)
        tests.loc[group.index, "p"] = [(1 + (np.abs(null - .5) >= abs(value - .5)).sum()) / (1 + len(null)) for value in group.auc]
    tests["q"] = tests.groupby("collection", observed=True).p.transform(bh)
    return tests.groupby("agent_id", observed=True).agg(tests=("rep", "size"), nominal=("p", lambda x: x.lt(.05).sum()), adjusted=("q", lambda x: x.lt(.05).sum())).reset_index(), tests


def pool_cutoffs(designs, allocations, predictions):
    rows = []
    for design, group in allocations.groupby("design_id", observed=True):
        selected = predictions[predictions.design_id.eq(design)]
        meta = selected.iloc[0]
        cells = contrasts(selected)
        task = cells.groupby("task_id", observed=True)[["auc", "excess"]].mean()
        rows.append(dict(agent_id=meta.agent_id, setting=meta.setting, stratum=meta.stratum, tasks=len(task), allocations=len(group), null_p99=group.excess.quantile(.99), observed_excess=task.excess.mean(), observed_auc=task.auc.mean()))
    return public_data.frame(rows)


def main():
    args = arguments(__doc__)
    counts, tests = calculate(read_table(args, "work_null_auc_tests.parquet"), read_table(args, "work_null_auc_refits.parquet"))
    write_table(args, "num_deployment_null", counts)
    write_table(args, "num_deployment_null_tests", tests)
    designs = read_table(args, "work_null_designs.csv")
    write_table(args, "num_deployment_null_cutoffs", pool_cutoffs(designs, read_table(args, "work_null_reference_allocations.parquet"), read_table(args, "work_null_observed_predictions.parquet")))
    unavailable = designs.retained_blocks.eq(0)
    two = designs.test_deployment_pool_min.eq(2) & designs.test_deployment_pool_max.eq(2)
    write_table(args, "num_deployment_null_coverage", public_data.frame([dict(item="contrasts_without_disjoint_samples", value=int(unavailable.sum())), dict(item="unavailable_contrasts_with_two_deployments", value=int((unavailable & two).sum()))]))


if __name__ == "__main__":
    main()
