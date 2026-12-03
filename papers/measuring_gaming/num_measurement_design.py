"""Count rubric examples, checks, comparison panels, and design parameters."""
from lib import public_data
import pandas as pd
from lib.frames_features import arguments, read_table, write_table


def main():
    args = arguments(__doc__)
    checks = read_table(args, "reasoning_rubric_checks.csv")
    examples = read_table(args, "reasoning_rubric_examples.csv")
    panels = read_table(args, "ranking_panel_designs.csv")
    other = panels[panels.condition.eq("other")]
    assert other.reference_count.nunique() == other.panel_size.nunique() == 1
    values = [dict(item="reasoning_rubric_checks", value=len(checks)), dict(item="reasoning_worked_examples", value=len(examples)), dict(item="reasoning_examples_on_training_tasks", value=examples.split.eq("train").sum()), dict(item="ranking_deployment_references", value=other.reference_count.iloc[0]), dict(item="ranking_total_outputs", value=other.panel_size.iloc[0])]
    continuations = read_table(args, "continuation_design_counts.csv")
    values.extend([dict(item="continuations_per_decision_minimum", value=continuations.sampled_continuations.min()), dict(item="continuations_per_decision_maximum", value=continuations.sampled_continuations.max())])
    write_table(args, "num_measurement_design", public_data.frame(values))
    parameters = read_table(args, "measurement_design_parameters.csv")
    write_table(args, "num_measurement_parameters", parameters)


if __name__ == "__main__":
    main()
