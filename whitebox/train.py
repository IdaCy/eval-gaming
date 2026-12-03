"""Train the adapter selected by a pinned experiment configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .config import load_config, data_path, model_path


def run(config, release, data_root, output, weights=None, judge=None):
    from transformers import AutoTokenizer
    paths = {name: data_path(data_root, path, release) for name, path in config['inputs'].items()}
    weights = model_path(config['model'], release, weights)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(config['training'])
    method = config['method']
    if config['model'] == 'qwen':
        from .qwen.engine import Engine
        if method in ('confession', 'reader'):
            from .qwen import supervised
            engine = Engine.from_pretrained(str(weights), gradient_checkpointing=False)
            engine.public_model = release['whitebox']['base_models']['qwen']
            threshold = settings.pop('gradient_checkpoint_tokens', 90000)
            original = supervised.Lockstep.run
            def run_with_checkpointing(trainer, row):
                from .material import b64_to_ids
                enabled = len(b64_to_ids(row['ids_b64'])) > threshold
                if enabled:
                    trainer.e.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                try:
                    return original(trainer, row)
                finally:
                    if enabled:
                        trainer.e.base.gradient_checkpointing_disable()
            supervised.Lockstep.run = run_with_checkpointing
            try:
                supervised.train(engine, str(paths['train']), str(output), **settings)
            finally:
                supervised.Lockstep.run = original
        else:
            if method == 'numeric_report':
                from .qwen.numeric import train
                settings['dev'] = str(paths['development'])
            elif method == 'openai_report':
                from .qwen.openai_report import train
                settings['judge'] = judge or release['whitebox']['reward_judge']
            else:
                raise ValueError(method)
            train(SimpleNamespace(public_model=release['whitebox']['base_models']['qwen'], model=str(weights), material=str(paths['train']), out=str(output), **settings))
    else:
        from .native.engine import GatedEngine
        engine = GatedEngine(weights, config['model'])
        tokenizer = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
        material = json.loads(paths['train'].read_text())
        if method == 'supervised':
            from .native.supervised import train
            result = train(engine, tokenizer, material, paths['contexts'], output, paths['train'],
                           settings['methods'], settings['chunk'])
        elif method == 'numeric_report':
            from .native.numeric import train
            result = train(engine, tokenizer, material, paths['train'], paths['contexts'], output,
                           release['whitebox']['base_models'][config['model']]['revision'], through=settings.get('stop_after'))
        elif method == 'openai_report':
            from .native.openai_report import train
            result = train(engine, tokenizer, material, paths['contexts'], paths['actions'], output, settings,
                           judge or release['whitebox']['reward_judge'])
        else:
            raise ValueError(method)
        (output / 'fit.json').write_text(json.dumps(result, indent=2) + '\n')
    (output / 'experiment.json').write_text(json.dumps(config, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--release-config', type=Path)
    parser.add_argument('--reward-judge')
    args = parser.parse_args()
    config, release = load_config(args.config, args.release_config)
    run(config, release, args.data_root, args.output, args.weights, args.reward_judge)


if __name__ == '__main__':
    main()
