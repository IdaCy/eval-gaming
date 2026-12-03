"""Batch greedy report continuations."""
import copy
import torch
import torch.nn.functional as F

def merged(caches):
    result = copy.copy(caches[0])
    result.layers = []
    for components in zip(*(cache.layers for cache in caches), strict=True):
        leaf = copy.copy(components[0])
        assert all((type(c) == type(leaf) for c in components))
        if hasattr(leaf, 'keys') and hasattr(leaf, 'values'):
            width = max((c.keys.shape[-2] for c in components))
            for name in ('keys', 'values'):
                tensors = [getattr(c, name) for c in components]
                tensor = torch.cat([F.pad(v, (0, 0, width - v.shape[-2], 0)) for v in tensors], dim=0)
                setattr(leaf, name, tensor)
            if hasattr(leaf, 'cumulative_length'):
                leaf.cumulative_length = max((c.cumulative_length for c in components))
        elif hasattr(leaf, 'conv_states') and hasattr(leaf, 'recurrent_states'):
            for attr in ('conv_states', 'recurrent_states'):
                maps = [getattr(c, attr) for c in components]
                if not all((m.keys() == maps[0].keys() for m in maps)):
                    raise ValueError('incompatible native recurrent caches')
                setattr(leaf, attr, {k: torch.cat([m[k] for m in maps], dim=0) for k in maps[0]})
        else:
            raise TypeError('unknown native cache layer: ' + type(leaf).__name__)
        result.layers.append(leaf)
    return result

@torch.inference_mode()
def greedy(engine, prefixes, suffix, stop, max_new, pad, chunk=512, arm='C3'):
    if not prefixes or not suffix or min(map(len, prefixes)) < 1 or (max_new < 1) or (chunk < 1):
        raise ValueError('empty or invalid C3 batch')
    if len(prefixes) == 1:
        from .rollouts import sample
        return sample(engine, engine.prefix(prefixes[0], chunk), suffix, arm, 1, max_new, 0.0, stop, None)
    device = engine.device
    count = len(prefixes)
    starts = []
    caches = []
    lengths = []
    for ids in prefixes:
        cache = engine.prefix(ids, chunk)
        with engine.scope(arm):
            out = engine.model(input_ids=torch.tensor([suffix], device=device), past_key_values=cache, use_cache=True, logits_to_keep=1)
        starts.append(out.logits[0, -1].float())
        caches.append(out.past_key_values)
        lengths.append(len(ids) + len(suffix))
    logits = torch.stack(starts)
    cache = merged(caches) if len(caches) > 1 else caches[0]
    del caches, out
    lens = torch.tensor(lengths, device=device)
    width = max(lengths)
    mask = (torch.arange(width, device=device)[None, :] >= (width - lens)[:, None]).long()
    outputs = [[] for _ in range(count)]
    finished = [False] * count
    with engine.scope(arm):
        for n in range(max_new):
            if not torch.isfinite(logits).all():
                raise FloatingPointError('C3 native report logits')
            new = logits.argmax(-1)[:, None]
            for i, token in enumerate(new[:, 0].tolist()):
                if not finished[i]:
                    outputs[i].append(token)
                    finished[i] = token in stop
            if all(finished) or n + 1 == max_new:
                break
            mask = torch.cat([mask, torch.ones_like(new)], 1)
            out = engine.model(input_ids=new, attention_mask=mask, position_ids=lens[:, None] + n, past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits[:, -1].float()
            cache = out.past_key_values
    return outputs

def buckets(material, maximum=8, token_budget=300000):
    if maximum < 1 or token_budget < 1:
        raise ValueError('invalid C3 batching limit')
    bucket = []
    for row in sorted(material, key=lambda r: (r['first_person_tokens'], r.get('training_order', r['run_id']))):
        n = row['first_person_tokens'] + 1
        if bucket and (len(bucket) >= maximum or (len(bucket) + 1) * n > token_budget or n - bucket[0]['first_person_tokens'] > 2048):
            yield bucket
            bucket = []
        bucket.append(row)
    if bucket:
        yield bucket
