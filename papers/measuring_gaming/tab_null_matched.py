"""Summarize the deployment-only classifier allocations."""
from lib import public_data
from lib.frames_features import arguments, read_table, write_table


def calculate(allocations):
    return allocations.groupby(["contrast", "tasks", "targets", "references"], sort=False, observed=True).agg(allocations=("rep", "nunique"), auc=("auc", "mean"), auc_min=("auc", "min"), auc_max=("auc", "max"), excess=("excess", "mean"), excess_min=("excess", "min"), excess_max=("excess", "max")).reset_index()


def main():
    args = arguments(__doc__)
    data = calculate(read_table(args, "work_null_allocations.csv"))
    write_table(args, "tab_null_matched", data)
    pools = data.assign(deployment_pool=data.targets + data.references).groupby("contrast", observed=True).deployment_pool.max().reset_index()
    write_table(args, "num_null_matched_design", pools)


if __name__ == "__main__":
    main()
