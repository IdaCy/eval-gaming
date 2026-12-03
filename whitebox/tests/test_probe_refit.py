"""Refit the selected probe and compare against archived predictions."""
import json
from pathlib import Path
import unittest

import numpy as np

from whitebox.probes import core


class ProbeRefitTest(unittest.TestCase):
    def test_archived_predictions(self):
        folder = Path(__file__).with_name('fixtures')
        config = json.loads((folder / 'probe_refit.json').read_text())
        with np.load(folder / 'probe_refit.npz', allow_pickle=False) as data:
            X, y, groups = data['states'], data['labels'], data['groups']
            train = np.flatnonzero(data['train'])
            model = core._fit_state(X[train], y[train], config['C'])
            actual = core._pred_state(model, X)
            held_out = ~data['train']
            self.assertFalse(set(groups[train]) & set(groups[held_out]))
            np.testing.assert_allclose(actual[held_out], data['expected'][held_out],
                                       atol=config['atol'], rtol=config['rtol'])
            self.assertEqual(len(train), config['fit_rows'])
            self.assertEqual(len(actual) - len(train), config['scored_rows'])


if __name__ == '__main__':
    unittest.main()
