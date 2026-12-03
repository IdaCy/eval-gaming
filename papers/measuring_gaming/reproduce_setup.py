"""Reproduce setup tables, numerical claims and Figure 2, then check paper values."""
from lib import public_data

import subprocess
import sys
from pathlib import Path
from lib.setup_io import arguments

SCRIPTS = [
    'fig_01_schematic', 'fig_02_verification', 'tab_interventions', 'tab_seen', 'tab_talk_agent',
    'tab_talk_standard', 'tab_agents', 'tab_run_counts', 'tab_witnesses',
    'num_tasks', 'num_runs', 'num_verification', 'num_request_realism', 'num_building',
    'num_validation', 'num_open_issues', 'num_standard', 'num_products',
    'num_parameters', 'num_limitations', 'num_probability_question', 'num_design', 'num_pilot_audit', 'num_inspection',
]

if __name__ == '__main__':
    args = arguments(__doc__)
    common = ['--data-root', str(args.data_root), '--output', str(args.output), '--config', str(args.config)]
    root = Path(__file__).resolve().parent
    for script in SCRIPTS:
        subprocess.run([sys.executable, str(root / (script + '.py')), *common], check=True)
    result = subprocess.run([sys.executable, str(root / 'check_setup.py'), *common])
    raise SystemExit(result.returncode)
