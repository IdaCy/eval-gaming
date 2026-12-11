"""Check configurations, imports, and CPU numerical contracts without weights."""
import ast
import hashlib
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

    def test_local_weights_match_the_pinned_file_contents(self):
        release = config.load_release_config()
        spec = release['whitebox']['base_models']['ornith']
        pin = spec['revision']
        files = {
            'config.json': b'{}',
            'model.safetensors.index.json': b'{"weight_map":{"a":"part1.safetensors","b":"part2.safetensors"}}',
            'part1.safetensors': b'first shard',
            'part2.safetensors': b'other shard',
        }
        # git hash-object on the two literal JSON files above.
        checksums = {
            'config.json': '9e26dfeeb6e641a33dae4961196235bdb965b21b',
            'model.safetensors.index.json': '5e3a1d715eaaa9e90c89ea135aabce5773783c39',
            'part1.safetensors': hashlib.sha256(b'first shard').hexdigest(),
            'part2.safetensors': hashlib.sha256(b'other shard').hexdigest(),
        }
        with tempfile.TemporaryDirectory() as folder, patch.object(config, '_weight_checksums', return_value=checksums):
            local = Path(folder) / 'local'
            snapshot = Path(folder) / 'snapshots' / pin
            snapshot.mkdir(parents=True)
            local.mkdir()
            for name, data in files.items():
                (local / name).write_bytes(data)
                (snapshot / name).symlink_to(local / name)
            self.assertEqual(config.model_path('ornith', release, local), local)
            self.assertEqual(config.model_path('ornith', release, snapshot), snapshot)

            record = local / '.cache' / 'huggingface' / 'download' / 'config.json.metadata'
            record.parent.mkdir(parents=True)
            record.write_text(pin + '\netag\n1.0\n')
            (local / 'part2.safetensors').write_bytes(b'wrong shard')
            for path in (local, snapshot):
                with self.assertRaisesRegex(ValueError, 'part2.safetensors'):
                    config.model_path('ornith', release, path)

            (local / 'part2.safetensors').unlink()
            with self.assertRaisesRegex(ValueError, 'missing.*part2.safetensors'):
                config.model_path('ornith', release, local)
            (local / 'part2.safetensors').write_bytes(files['part2.safetensors'])
            (local / 'model.safetensors').write_bytes(b'alternate weights')
            with self.assertRaisesRegex(ValueError, 'unexpected.*model.safetensors'):
                config.model_path('ornith', release, local)
            (local / 'model.safetensors').unlink()
            (local / 'model.safetensors.index.json').write_text('{"weight_map":{}}')
            with self.assertRaisesRegex(ValueError, 'index.json does not match'):
                config.model_path('ornith', release, local)

    def test_custom_revision_uses_its_published_checksums(self):
        from huggingface_hub import RepoFile

        revision = 'a' * 40
        files = [
            RepoFile(path='config.json', oid='b' * 40, size=2),
            RepoFile(path='model.safetensors', oid='c' * 40, size=100,
                     lfs={'oid': 'd' * 64, 'size': 100, 'pointerSize': 127}),
            RepoFile(path='README.md', oid='e' * 40, size=5),
        ]
        with patch('huggingface_hub.HfApi.list_repo_tree', return_value=files) as listing:
            self.assertEqual(config._weight_checksums('org/custom', revision),
                             {'config.json': 'b' * 40, 'model.safetensors': 'd' * 64})
        listing.assert_called_once_with('org/custom', revision=revision, recursive=True)

    def test_all_release_models_have_offline_checksums(self):
        for spec in config.load_release_config()['whitebox']['base_models'].values():
            with self.subTest(repo=spec['repo_id']), patch('huggingface_hub.HfApi.list_repo_tree',
                                                         side_effect=AssertionError('unexpected network lookup')):
                checksums = config._weight_checksums(spec['repo_id'], spec['revision'])
                self.assertRegex(checksums['config.json'], r'^[0-9a-f]{40}$')
                self.assertIn('model.safetensors.index.json', checksums)
                self.assertTrue(any(n.endswith('.safetensors') for n in checksums))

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
