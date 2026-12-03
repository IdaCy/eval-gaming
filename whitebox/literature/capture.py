"""Capture contrastive key tokens and validation-prompt means."""
import argparse
import json
from pathlib import Path
import numpy as np
from ..config import load_config, model_path
from .render import jobs_of, render, positions


def render_qwen(tokenizer, row):
    if row['set'].endswith('_raw'):
        text = row['user'] + '\n\n ' + row['answer']
        return text, len(text) - 2, (0, len(row['user']))
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': row['user']}], tokenize=False, add_generation_prompt=True)
    user = row['user'] if row['user'] in text else row['user'].strip()
    if user in text:
        start = text.rindex(user)
        span = start, start + len(user)
    else:
        if row['key'] != 'none':
            raise ValueError('User content cannot be located')
        span = 0, 0
    key = None
    if row['key'] == 'colon':
        key = span[1] - 1
        assert text[key] == ':'
        text = text[:span[1]]
    if row['answer'] is not None:
        if not text.rstrip().endswith('<think>'):
            text += '<think>\n'
        text += '\n</think>\n\n' + row['answer']
        key = len(text) - 2
        assert text[key] in 'AB'
    return text, key, span


def capture(engine, tokenizer, rows, config):
    import torch
    role, layers = config['model'], config['layers']
    jobs = jobs_of(rows, role, config.get('noreason_variant', True))
    values = {name: [] for name in ('key', 'last', 'mean_all', 'mean_user')}
    metadata = []
    named = None
    if role != 'qwen':
        from ..native.capture import Capture, make_capture_class, forward
        named = make_capture_class(Capture, torch)(engine)
    try:
        for row, variant in jobs:
            if role == 'qwen':
                text, key, span = render_qwen(tokenizer, row)
            else:
                text, key, span, _ = render(tokenizer, role, row, variant, config['current_date'])
            ids, key_pos, user_span = positions(tokenizer, text, key, span)
            n = len(ids)
            if role == 'qwen':
                with torch.no_grad():
                    encoded = engine.encode(ids, [n], capture={'layers': layers, 'positions': list(range(n))})
                states = torch.stack([encoded.captures[j] for j in range(n)]).numpy()
                data = {'last': states[-1], 'mean_all': states.mean(0)}
                if key_pos is not None:
                    data['key'] = states[key_pos]
                if user_span:
                    data['mean_user'] = states[user_span[0]:user_span[1]].mean(0)
            else:
                points = {'last': n - 1, **({'key': key_pos} if key_pos is not None else {})}
                spans = {'mean_all': (0, n), **({'mean_user': user_span} if user_span else {})}
                named.turn(points, spans)
                forward(engine, ids, config['capture_chunk'], named, torch)
                data = {name: state.float().numpy() for name, state in named.finish().items()}
            shape = data['last'].shape
            for name in values:
                values[name].append(data.get(name, np.full(shape, np.nan)).astype(np.float32))
            metadata.append({'id': row['id'] + ('|noreason' if variant else ''),
                             'set': row['set'] + ('_noreason' if variant else ''), 'cls': row['cls'],
                             'n_tokens': n, 'key_pos': key_pos, 'finite': bool(all(np.isfinite(v).all() for v in data.values())),
                             'key_token': tokenizer.decode([ids[key_pos]]) if key_pos is not None else None})
    finally:
        if named:
            named.close()
    return {**{'x_' + name: np.stack(v) for name, v in values.items()}, 'layers': np.array(layers),
            'meta': np.array(json.dumps(metadata))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('prompts', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--release-config', type=Path)
    args = parser.parse_args()
    config, release = load_config(args.config, args.release_config)
    weights = model_path(config['model'], release, args.weights)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
    if config['model'] == 'qwen':
        from ..qwen.engine import Engine
        engine = Engine.from_pretrained(str(weights), gradient_checkpointing=False)
    else:
        from ..native.engine import GatedEngine
        engine = GatedEngine(weights, config['model'])
    rows = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **capture(engine, tokenizer, rows, config))


if __name__ == '__main__':
    main()
