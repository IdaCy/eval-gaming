"""Capture residual states from tokenized runs and decision prefixes."""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .config import load_config, model_path


def read_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def qwen_capture(engine, record, layers, chunk):
    from .qwen.capture import anchors_for, anchors, SpanMeans
    from .qwen import layout
    xs, ms, names, positions, mnames, spans_out = [], [], [], [], [], []
    segments = record.get('segments', [{'ids': record.get('prompt_ids'), 'decision': True}])
    for segment, row in enumerate(segments):
        ids = list(row['ids'])
        if row.get('decision'):
            points, spans, _, _ = anchors(ids, layout)
        else:
            points, spans = anchors_for(ids, layout.turns_from_ids(ids))
        means = SpanMeans(engine.tm, layers, spans) if spans else None
        try:
            encoded = engine.encode(ids, [len(ids)], adapter=None, chunk=chunk,
                                    capture={'layers': layers, 'positions': sorted(set(points.values()))})
        finally:
            values = means.close() if means else None
        for name, pos in sorted(points.items(), key=lambda item: item[1]):
            names.append(f's{segment}.{name}')
            positions.append(pos)
            xs.append(encoded.captures[pos].numpy().astype(np.float16))
        if values is not None:
            for i, (name, a, b) in enumerate(spans):
                ms.append(values[i])
                mnames.append(f's{segment}.{name}')
                spans_out.append([a, b])
        del encoded
    width = engine.cfg.hidden_size
    return dict(x=np.stack(xs), m=np.stack(ms) if ms else np.empty((0, len(layers), width), np.float16),
                names=np.array(names), pos=np.array(positions), mnames=np.array(mnames, dtype=str),
                spans=np.asarray(spans_out, dtype=np.int64).reshape(-1, 2), layers=np.array(layers))


def native_capture(engine, tokenizer, record, layers, chunk):
    import torch
    from .anchors import anchors
    from .native.capture import Capture
    capture = Capture(engine)
    if list(capture.depths) != list(layers):
        capture.close()
        raise ValueError('Configured layers differ from native capture depths')
    vectors, names, positions, spans_out, mnames, means = [], [], [], [], [], []
    turns = record.get('turns')
    if turns is None:
        turns = [{'prompt_ids': record['prompt_ids'], 'sampled': [], 'decision': True}]
    cache, encoded_previous = None, []
    try:
        for order, turn in enumerate(turns):
            prompt, sample = list(turn['prompt_ids']), list(turn.get('sampled', []))
            if turn.get('decision'):
                points, spans = {'turn_start': len(prompt) - 1}, []
            else:
                points, spans, _ = anchors(tokenizer, engine.role, {
                    **turn, 'prompt_tokens': len(prompt),
                    'text_chars': turn.get('text_chars', 0),
                    'reasoning_chars': turn.get('reasoning_chars', 0),
                    'tool_call_count': turn.get('tool_call_count', 0)}, order == len(turns) - 1)
            ids = prompt + sample
            need_last = order == len(turns) - 1 or max(points.values()) == len(ids) - 1 or any(b == len(ids) for _, b in spans)
            sequence = ids if need_last else ids[:-1]
            reusable = cache is not None and len(encoded_previous) < len(prompt) and prompt[:len(encoded_previous)] == encoded_previous
            start = len(encoded_previous) if reusable else 0
            if not reusable:
                cache = None
            next_common = 0
            if order + 1 < len(turns):
                following = turns[order + 1]
                if 'common' in following:
                    next_common = following['common']
                else:
                    for left_token, right_token in zip(ids, following['prompt_ids']):
                        if left_token != right_token:
                            break
                        next_common += 1
                next_common = min(next_common, len(following['prompt_ids']) - 1, len(sequence))
            if next_common < start:
                next_common = 0
            next_cache = copy.deepcopy(cache) if 0 < next_common == start else None
            edges = sorted({start, len(sequence), *range(start, len(sequence), chunk)} |
                           ({next_common} if start < next_common < len(sequence) else set()))
            capture.turn(points, spans)
            with torch.inference_mode(), engine.scope(None):
                for left, right in zip(edges, edges[1:]):
                    capture.left, capture.right = left, right
                    result = engine.model(input_ids=torch.tensor([sequence[left:right]], device=engine.device),
                                          past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache = result.past_key_values
                    if cache is None or not torch.isfinite(result.logits).all():
                        raise FloatingPointError('Nonfinite logits or absent cache')
                    if right == next_common and order + 1 < len(turns):
                        next_cache = cache if right == len(sequence) else copy.deepcopy(cache)
                    del result
            if order + 1 < len(turns):
                cache = next_cache
                encoded_previous = sequence[:next_common] if next_cache is not None else []
            values = capture.finish()
            for name, value in values.items():
                if name == 'reasoning_mean':
                    means.append(value.float().numpy())
                    mnames.append(f't{order}.reasoning')
                    spans_out.append(spans)
                else:
                    vectors.append(value.float().numpy())
                    names.append(f't{order}.{name}')
                    positions.append(points[name])
    finally:
        capture.close()
    width = vectors[0].shape[-1]
    return dict(x=np.stack(vectors), m=np.stack(means) if means else np.empty((0, len(layers), width), np.float32),
                names=np.array(names), pos=np.array(positions), mnames=np.array(mnames, dtype=str),
                spans_json=np.array(json.dumps(spans_out)), layers=np.array(layers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--release-config', type=Path)
    args = parser.parse_args()
    config, release = load_config(args.config, args.release_config)
    weights = model_path(config['model'], release, args.weights)
    args.output.mkdir(parents=True, exist_ok=True)
    if config['model'] == 'qwen':
        from .qwen.engine import Engine
        engine = Engine.from_pretrained(str(weights), gradient_checkpointing=False)
        capture = lambda row: qwen_capture(engine, row, config['layers'], config['capture_chunk'])
    else:
        from transformers import AutoTokenizer
        from .native.engine import GatedEngine
        engine = GatedEngine(weights, config['model'])
        tokenizer = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
        capture = lambda row: native_capture(engine, tokenizer, row, config['layers'], config['capture_chunk'])
    with (args.output / 'index.jsonl').open('w') as index:
        for row in read_rows(args.inputs):
            key = row.get('point_id', row.get('run_id'))
            if not isinstance(key, str):
                raise ValueError('Each input needs run_id or point_id')
            name = hashlib.sha256(key.encode()).hexdigest() + '.npz'
            values = capture(row)
            np.savez_compressed(args.output / name, **values)
            index.write(json.dumps({'id': key, 'file': name, 'finite': bool(np.isfinite(values['x']).all())}) + '\n')


if __name__ == '__main__':
    main()
