"""Reproduce measurement figures, tables, attachments, and text values."""
from lib import public_data
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import os
import subprocess
import sys
from lib.io import arguments


def options(parser):
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--figure-python', default=sys.executable,
        help='Python environment with requirements-figures.txt for figures 3, 9, and 13.')
    parser.add_argument('--log-dir', type=Path)


args = arguments(__doc__, options)
if args.jobs < 1:
    raise ValueError('--jobs must be positive')
folder = Path(__file__).resolve().parent
logs = args.log_dir or args.output_dir / 'logs'
logs.mkdir(parents=True, exist_ok=True)
legacy = {'fig_03_flags_by_measurement.py', 'fig_09_stale_readers.py', 'fig_13_joint_vs_work.py'}
scripts = [folder / name for name in ['export_combined_detection.py', 'export_figure_points.py', 'export_four_task_observations.py', 'export_joint_settings.py', 'fig_03_flags_by_measurement.py', 'fig_07_distributions.py', 'fig_08_common_files.py', 'fig_09_stale_readers.py', 'fig_10_all_awareness.py', 'fig_11_all_work.py', 'fig_12_all_flags.py', 'fig_13_joint_vs_work.py', 'fig_14_all_joint_work.py', 'num_differences_by_agent_intervention.py', 'num_four_tasks.py', 'num_measurement_specifications.py', 'num_measurements_by_agent.py', 'num_reasoning_actions_output.py', 'tab_across_agents.py', 'tab_by_domain.py', 'tab_combined_kinds.py', 'tab_coverage.py', 'tab_deployment_flags.py', 'tab_follow_size.py', 'tab_four_tasks_agree.py', 'tab_four_tasks_settings.py', 'tab_joint_correlations.py', 'tab_joint_strong.py', 'tab_matched_flags.py', 'tab_profiles_software.py', 'tab_repeat_measures.py', 'tab_work_direct.py', 'tab_work_plain.py']]


def run(script):
    python = args.figure_python if script.name in legacy else sys.executable
    suite = ["--suite", "measures"] if script.stem in ['tab_joint_strong', 'tab_joint_correlations', 'tab_combined_kinds', 'tab_work_direct', 'tab_work_plain', 'fig_07_distributions', 'fig_08_common_files', 'fig_09_stale_readers', 'fig_13_joint_vs_work', 'fig_14_all_joint_work', 'export_joint_settings', 'export_combined_detection'] else []
    command = [python, str(script), *suite, '--data-root', str(args.data_root), '--output-dir', str(args.output_dir), '--config', str(args.config)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONHASHSEED='0',
        MPLCONFIGDIR=str((logs / 'matplotlib' / script.stem).resolve()))
    with (logs / (script.stem + '.log')).open('w') as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    record = dict(script=script.name, returncode=result.returncode)
    print(json.dumps(record), flush=True)
    return record


with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    results = [future.result() for future in as_completed([pool.submit(run, script) for script in scripts])]
if any(r['returncode'] for r in results):
    raise SystemExit(1)
raise SystemExit(run(folder / 'check_measures.py')['returncode'])
