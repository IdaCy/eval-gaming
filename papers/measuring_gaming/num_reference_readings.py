"""Count selected readings and comparisons with revised deployment references."""
from lib import public_data
import pandas as pd
from lib.frames_features import K, arguments, read_table, write_table


def calculate(initial, revisions):
    targets = initial[initial.role.eq("flagged")]
    rows = [dict(item="initial_agent_setting_combinations", value=targets.selection_group.nunique()), dict(item="initial_target_cards", value=len(targets)), dict(item="initial_distinct_runs", value=len(initial.drop_duplicates(K)))]
    for selection, group in targets.groupby("selection", observed=True):
        rows.append(dict(item="initial_" + selection + "_targets", value=len(group)))
        rows.append(dict(item="initial_" + selection + "_maximum_per_group", value=group.groupby("selection_group", observed=True).size().max()))
    paired = revisions[revisions.in_paired_comparison]
    rows.extend([dict(item="reassessed_with_same_workspace_references", value=len(paired)), dict(item="reassessed_originally_matched_references", value=(~paired.affected).sum()), dict(item="reassessed_repaired_references", value=paired.affected.sum()), dict(item="reference_reassessment_changed_consensus", value=paired.original.ne(paired.revised).sum())])
    return public_data.frame(rows)


def main():
    args = arguments(__doc__)
    result = calculate(read_table(args, "initial_reading_selection.parquet"), read_table(args, "deployment_reference_reassessment.parquet"))
    assignments = read_table(args, "initial_reader_assignments.csv")
    result = public_data.concat([result, public_data.frame([dict(item="initial_reader_sections", value=assignments.reader_id.nunique())])], ignore_index=True)
    write_table(args, "num_reference_readings", result)


if __name__ == "__main__":
    main()
