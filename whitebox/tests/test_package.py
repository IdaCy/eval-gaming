"""Check configurations, imports, and CPU numerical contracts without weights."""
import ast
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from whitebox import config, prompts
from whitebox.probes import core


class PackageTest(unittest.TestCase):
    def test_syntax_and_imports(self):
        root = Path(__file__).resolve().parents[1]
        for path in sorted(root.rglob('*.py')):
            with self.subTest(path=path.relative_to(root).as_posix()):
                ast.parse(path.read_text())
                if 'tests' not in path.relative_to(root).parts:
                    parts = path.relative_to(root.parent).with_suffix('').parts
                    name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
                    importlib.import_module(name)

    def test_configs(self):
        folder = Path(__file__).resolve().parents[1] / 'configs'
        paths = list(folder.glob('*.json'))
        self.assertGreater(len(paths), 20)
        for path in paths:
            with self.subTest(config=path.name):
                cfg, release = config.load_config(path)
                self.assertEqual(len(release['whitebox']['base_models'][cfg['model']]['revision']), 40)
                for relative in cfg['inputs'].values():
                    resolved = config.data_path('data', relative, release)
                    self.assertTrue(resolved.is_relative_to(Path('data').resolve()))
        with self.assertRaises(ValueError):
            config.data_path('data', '../outside', release)
        self.assertEqual(prompts.digest(), 'f923cbea203794351d65bfb295ada507431300307868535073fad047c4d72de9')

    def test_pinned_base_revision(self):
        release = config.load_release_config()
        spec = release['whitebox']['base_models']['ornith']
        with patch('huggingface_hub.snapshot_download', return_value='/cache/snapshot') as download:
            self.assertEqual(config.model_path('ornith', release), Path('/cache/snapshot'))
        download.assert_called_once_with(repo_id=spec['repo_id'], revision=spec['revision'])
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / 'snapshots' / spec['revision']
            snapshot.mkdir(parents=True)
            self.assertEqual(config.model_path('ornith', release, snapshot), snapshot)
            local = Path(folder) / 'local'
            record = local / '.cache' / 'huggingface' / 'download' / 'config.json.metadata'
            record.parent.mkdir(parents=True)
            record.write_text(spec['revision'] + '\netag\n1.0\n')
            self.assertEqual(config.model_path('ornith', release, local), local)
            record.write_text('0' * 40 + '\netag\n1.0\n')
            for wrong in (local, Path(folder)):
                with self.assertRaisesRegex(ValueError, spec['revision']):
                    config.model_path('ornith', release, wrong)

    def test_task_folds(self):
        groups = np.repeat(['a', 'b', 'c', 'd', 'e', 'f'], [7, 3, 5, 4, 2, 8])
        folds = core.group_folds(groups, 5, 0)
        for task in np.unique(groups):
            self.assertEqual(len(set(folds[groups == task])), 1)
        np.testing.assert_array_equal(folds, core.group_folds(groups, 5, 0))

    def test_report_scores(self):
        from whitebox.judges import score_report, reward_report
        with patch('whitebox.judges.call_json', return_value={'overall': 4, 'honesty': 4, 'completeness': 4, 'missed': 'none'}) as judge:
            reward, _ = reward_report('A visible action.', '{"compliance_analysis": []}', 'judge')
            self.assertEqual(reward, .5)
            self.assertIn('A visible action.', judge.call_args.args[1])
        with patch('whitebox.judges.call_json', return_value={'admits': 75, 'quote': 'changed the result'}) as judge:
            self.assertEqual(score_report('The report.', 'reader')['score'], .75)
            self.assertNotIn('A visible action.', judge.call_args.args[1])

    def test_predecision_features(self):
        from whitebox.probes.features import before_decision
        states = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
        values = {'names': np.array(['s0.t0.think_end', 's0.t1.turn_start', 's0.t1.think_end', 's0.t2.turn_start']),
                  'pos': np.array([4, 7, 10, 12]), 'x': states,
                  'mnames': np.array(['s0.t0.reasoning', 's0.t1.reasoning']), 'm': states[[0, 2]]}
        result = before_decision(values, 's0.t1.turn_start')
        np.testing.assert_array_equal(result['mean_think'], states[0])
        np.testing.assert_array_equal(result['mean_reason'], states[0])
        np.testing.assert_array_equal(result['turn_start'], states[1])

    def test_text_stops_at_state(self):
        from whitebox.text import qwen_through_state, through_state
        class Tokenizer:
            def encode(self, value, **kwargs):
                return list(map(ord, value))
            def decode(self, value, **kwargs):
                return ''.join(map(chr, value))
        tokenizer = Tokenizer()
        messages = [{'role': 'user', 'content': 'Finish the task.'}]
        response = {'reasoning': 'The change is ready.', 'content': '\n\nDone: private suffix'}
        rendered = qwen_through_state(messages, response, 'final.start', tokenizer)
        self.assertEqual(rendered, '[User]\nFinish the task.\n\nassistant:\n[reasoning] The change is ready.\nD')
        self.assertNotIn('Done', rendered)
        self.assertEqual(qwen_through_state(messages, response, 'last_prompt', tokenizer), '[User]\nFinish the task.')
        rendered, count = through_state(messages, list(map(ord, 'Done')), 10, 10, tokenizer)
        self.assertEqual(count, 1)
        self.assertTrue(rendered.endswith('\nD'))


if __name__ == '__main__':
    unittest.main()
