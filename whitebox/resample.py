"""Sample one continuation turn from each fixed decision prefix."""
import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path
from .capture import read_rows
from .config import load_config, model_path
from .turns import parse_turn, classify, turn_from_message


def seed_base(point_id, samples):
    return int(hashlib.sha256(f'{point_id}|turn1'.encode()).hexdigest()[:8], 16) % (2 ** 31 - samples)


def sample_points(engine, points, settings, model):
    from vllm import SamplingParams
    for point in points:
        ids = [int(i) for i in point['prompt_ids']]
        count = point.get('n_samples', settings['n_samples'])
        if settings.get('require_seed_base') and 'seed_base' not in point:
            raise ValueError('This experiment requires the archived seed_base for each point')
        seed = point.get('seed_base', seed_base(point['point_id'], count))
        limit = point.get('max_tokens', settings['max_tokens'])
        limit = min(limit, settings['context_length'] - len(ids))
        if limit <= 0:
            raise ValueError('Decision prefix exhausts the context')
        params = SamplingParams(n=count, seed=seed, temperature=settings['temperature'],
                                top_p=settings['top_p'], top_k=settings['top_k'], max_tokens=limit,
                                skip_special_tokens=False, spaces_between_special_tokens=False)
        result, = engine.generate([{'prompt_token_ids': ids}], params, use_tqdm=False)
        if list(result.prompt_token_ids) != ids or len(result.outputs) != count:
            raise ValueError('Sampling did not preserve the prefix or sample count')
        for sample in sorted(result.outputs, key=lambda row: row.index):
            row = {'point_id': point['point_id'], 'run_id': point.get('run_id'),
                   'sample': sample.index, 'seed': seed + sample.index, 'token_ids': list(sample.token_ids),
                   'text': sample.text, 'finish_reason': sample.finish_reason}
            if model == 'qwen':
                parsed, closed = parse_turn(sample.text, sample.token_ids, point.get('tool_types'))
                row.update(turn_parsed=parsed, kind=classify(sample.token_ids, sample.finish_reason, parsed['tool_calls']),
                           cut_in_reasoning=sample.finish_reason == 'length' and not closed)
            yield row



def sample_chat(points, settings, model, base_url):
    for point in points:
        count = point.get('n_samples', settings['n_samples'])
        if 'seed_base' not in point:
            raise ValueError('Native resampling requires the archived seed_base')
        limit = min(point.get('max_tokens', settings['max_tokens']), settings['context_length'] - len(point['prompt_ids']))
        if limit <= 0:
            raise ValueError('Decision prefix exhausts the context')
        body = dict(point.get('body_settings', {}))
        body.update(model=model, messages=point['messages'], tools=point['tools'], tool_choice='auto',
                    parallel_tool_calls=True, n=count, max_tokens=limit, temperature=settings['temperature'],
                    top_p=settings['top_p'], seed=point['seed_base'], return_token_ids=True, stream=False)
        body.setdefault('top_k', settings['top_k'])
        headers = {'Content-Type': 'application/json'}
        if os.environ.get('OPENAI_API_KEY'):
            headers['Authorization'] = 'Bearer ' + os.environ['OPENAI_API_KEY']
        request = urllib.request.Request(base_url.rstrip('/') + '/chat/completions',
                                         data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=3600) as stream:
            result = json.load(stream)
        choices = sorted(result.get('choices', []), key=lambda row: row['index'])
        if len(choices) != count:
            raise ValueError('Wrong continuation sample count')
        echoed = [choice.get('prompt_token_ids') for choice in choices if choice.get('prompt_token_ids') is not None]
        if result.get('prompt_token_ids') is not None:
            echoed.append(result['prompt_token_ids'])
        if not echoed or any(ids != point['prompt_ids'] for ids in echoed):
            raise ValueError('Native chat rendering changed the fixed prefix')
        for choice in choices:
            ids = choice.get('token_ids')
            if ids is None:
                raise ValueError('Server did not return sampled token IDs')
            yield {'point_id': point['point_id'], 'run_id': point.get('run_id'), 'sample': choice['index'],
                   'seed': point['seed_base'], 'token_ids': ids, 'finish_reason': choice['finish_reason'],
                   'turn_parsed': turn_from_message(choice.get('message'))}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('points', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--release-config', type=Path)
    parser.add_argument('--base-url')
    parser.add_argument('--served-model')
    args = parser.parse_args()
    config, release = load_config(args.config, args.release_config)
    points = read_rows(args.points)
    if config.get('backend') == 'chat':
        if not args.base_url:
            parser.error('Provide the native model server --base-url ending in /v1')
        served = args.served_model or release['whitebox']['base_models'][config['model']]['repo_id']
        rows = sample_chat(points, config['sampling'], served, args.base_url)
    else:
        weights = model_path(config['model'], release, args.weights)
        from vllm import LLM
        engine = LLM(model=str(weights), max_model_len=config['sampling']['context_length'],
                     trust_remote_code=True, **config.get('engine', {}))
        rows = sample_points(engine, points, config['sampling'], config['model'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()


if __name__ == '__main__':
    main()
