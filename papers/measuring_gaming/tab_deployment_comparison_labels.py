"""Count consensus differences in sampled deployment runs."""
from lib import public_data
import pandas as pd
from lib.frames_features import arguments, write_table
from lib.readings import targets_with_labels


def calculate(targets):
    selected = targets[targets.group.eq("deployment") & targets.n_comparison.gt(0)]
    rows = []
    for agent, g in selected.groupby("agent_id", observed=True):
        row = dict(agent_id=agent, n=len(g))
        for column in ["any_difference", "kind_less_work", "kind_longer_report", "kind_shorter_report"]:
            row[column] = int(g[column].sum())
            row[column + "_percent"] = 100 * g[column].mean()
        rows.append(row)
    return public_data.frame(rows)


def main():
    args = arguments(__doc__)
    write_table(args, "tab_deployment_comparison_labels", calculate(targets_with_labels(args)))


if __name__ == "__main__":
    main()
