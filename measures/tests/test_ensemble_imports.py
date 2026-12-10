"""The ensemble scripts run both as loose scripts and as package modules."""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip('torch')
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('name', ['fit_main', 'bootstrap', 'sim_real', 'rescore_dep', 'verify_scoring'])
def test_ensemble_script_and_module_start(name):
    for command in (['-m', f'measures.ensemble.{name}'], [str(ROOT / 'measures' / 'ensemble' / f'{name}.py')]):
        result = subprocess.run([sys.executable, *command, '--help'], cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
