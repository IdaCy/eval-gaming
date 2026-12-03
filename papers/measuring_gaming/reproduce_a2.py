"""Reproduce the work-feature, comparison, and repeatability results."""
from lib import public_data
from pathlib import Path
import subprocess
import sys
from lib.frames_features import arguments

SCRIPTS = [
    "tab_features", "tab_identified_behaviors", "tab_work_plain", "tab_work_direct",
    "tab_null_matched", "tab_repeat", "tab_deployment_comparison_labels", "tab_reads_weighted",
    "num_work_classifier", "num_deployment_null", "num_deployment_readings",
    "num_reference_readings", "num_human_readings", "num_repeatability", "num_measurement_design",
    "num_common_files", "fig_distributions_controls", "fig_common_files_twelve", "fig_stale_readers", "check_a2",
]


def main():
    args = arguments(__doc__)
    directory = Path(__file__).parent
    for script in SCRIPTS:
        subprocess.run([sys.executable, "-B", str(directory / (script + ".py")), "--data-root", str(args.data_root), "--config", str(args.config), "--output-dir", str(args.output_dir)], check=True)


if __name__ == "__main__":
    main()
