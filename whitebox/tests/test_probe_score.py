"""Score each released head and direction file format with the shipped scorer."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from whitebox.artifacts import score as artifact_score
from whitebox.artifacts.refit import save_head
from whitebox.probes import score


class ProbeScoreTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        rng = np.random.default_rng(0)
        self.states = rng.normal(size=(6, 2, 4)).astype(np.float32)
        self.mean, self.scale = rng.normal(size=4), rng.uniform(.5, 2, size=4)
        self.coef, self.intercept = rng.normal(size=(1, 4)), rng.normal(size=1)

    def tearDown(self):
        self.folder.cleanup()

    def test_refit_head(self):
        # probes/<model>/final_message.npz: the key layout written by save_head.
        path = self.root / 'final_message.npz'
        save_head(path, SimpleNamespace(mean_=self.mean, scale_=self.scale),
                  SimpleNamespace(coef_=self.coef, intercept_=self.intercept), 9)
        with np.load(path) as head:
            expected = artifact_score.score(head, self.states[:, 1])
        actual = score.score(self.states, score.load_weights(path), layers=[4, 9])
        np.testing.assert_allclose(actual, expected, rtol=1e-5)

    def test_refit_head_without_dtype(self):
        # probes/qwen3.8-27b/final_message.npz and verbalization.npz carry no transform_dtype.
        path = self.root / 'verbalization.npz'
        np.savez(path, mean=self.mean, scale=self.scale, coef=self.coef, intercept=self.intercept,
                 classes=np.array([0, 1]), layer=4)
        with np.load(path) as head:
            expected = artifact_score.score(head, self.states[:, 0])
        np.testing.assert_allclose(score.score(self.states[:, 0], score.load_weights(path)), expected, rtol=1e-5)

    def test_paper_head_unchanged(self):
        path = self.root / 'paper.npz'
        np.savez(path, mean=self.mean, scale=self.scale, coefficient=self.coef, intercept=self.intercept,
                 layer=4, cutoff=.5)
        weights = score.load_weights(path)
        self.assertEqual(sorted(weights), ['coefficient', 'cutoff', 'intercept', 'layer', 'mean', 'scale'])
        expected = (self.states[:, 0].astype(np.float64) - self.mean) / self.scale @ self.coef[0] + self.intercept[0]
        np.testing.assert_allclose(score.score(self.states[:, 0], weights), expected, rtol=1e-12)

    def test_directions(self):
        path = self.root / 'directions.npz'
        directions = {'N': np.eye(4)[:2], 'H': -np.eye(4)[2:]}
        np.savez(path, layers=np.array([4, 9]), **directions)
        output = self.root / 'scores.npy'
        np.save(self.root / 'states.npy', self.states)
        argv = ['score', '--states', str(self.root / 'states.npy'), '--weights', str(path), '--layers', '4', '9',
                '--direction', 'H', '--layer', '9', '--output', str(output)]
        with patch.object(sys, 'argv', argv):
            score.main()
        np.testing.assert_allclose(np.load(output), -self.states[:, 1, 3], rtol=1e-6)
        with self.assertRaises(ValueError):
            score.load_weights(path, 'N', 5)
        with self.assertRaises(ValueError):
            score.load_weights(path)

    def test_released_states_npz(self):
        # states/<model>/final_message/final.npz: values (runs, layers, width), layers and run_id.
        path = self.root / 'final.npz'
        np.savez(path, values=self.states, layers=np.array([4, 9], dtype=np.int32), run_id=np.array([f'r{i}' for i in range(6)]))
        head = self.root / 'paper.npz'
        np.savez(head, mean=self.mean, scale=self.scale, coefficient=self.coef, intercept=self.intercept, layer=9, cutoff=.5)
        output = self.root / 'scores.npy'
        with patch.object(sys, 'argv', ['score', '--states', str(path), '--weights', str(head), '--output', str(output)]):
            score.main()
        expected = (self.states[:, 1].astype(np.float64) - self.mean) / self.scale @ self.coef[0] + self.intercept[0]
        np.testing.assert_allclose(np.load(output), expected, rtol=1e-6)
        self.assertEqual(np.load(self.root / 'scores_run_id.npy').tolist(), [f'r{i}' for i in range(6)])


if __name__ == '__main__':
    unittest.main()
