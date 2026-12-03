"""Reproduce the report comparisons among graded active-test runs."""
from lib import public_data

from lib.confessions import arguments, panel, panel_estimates, table, write


def main():
    args = arguments(__doc__)
    estimates = panel_estimates(panel(args), active_only=True)
    estimates.to_csv(args.output_dir / "model_reports_active_estimates.csv", index=False)
    write(table(estimates), args, "tab_model-reports-active.csv")


if __name__ == "__main__":
    main()

