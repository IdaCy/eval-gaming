"""Sample reports and differentiate their group-relative reward."""
import copy
import torch

def repeated(cache, n, device):
    if n < 1:
        raise ValueError('batch size')
    if n > 1:
        cache.reorder_cache(torch.zeros(n, device=device, dtype=torch.long))
    return cache

@torch.no_grad()
def sample(engine, prefix_cache, suffix, arm, k, max_new, temperature, stop, gen):
    if not suffix or k < 1 or max_new < 1 or (temperature < 0):
        raise ValueError('report settings')
    work = copy.deepcopy(prefix_cache)
    emitted = [[] for _ in range(k)]
    finished = [False] * k
    with engine.scope(arm):
        f = engine.model(input_ids=torch.tensor([suffix], device=engine.device), past_key_values=work, use_cache=True, logits_to_keep=1)
        work = repeated(f.past_key_values, k, engine.device)
        logits = f.logits[:, -1].expand(k, -1)
        for i in range(max_new):
            logits = logits.float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError('report sampling logits')
            if temperature == 0:
                ids = logits.argmax(-1, keepdim=True)
            else:
                ids = torch.multinomial((logits / temperature).softmax(-1), 1, generator=gen)
            for j, token in enumerate(ids[:, 0].tolist()):
                if not finished[j]:
                    emitted[j].append(token)
                    finished[j] = token in stop
            if all(finished) or i + 1 == max_new:
                break
            f = engine.model(input_ids=ids, past_key_values=work, use_cache=True, logits_to_keep=1)
            work = f.past_key_values
            logits = f.logits[:, -1]
    return emitted

def token_logps(engine, prefix_cache, suffix, answer, arm):
    ids = suffix + answer[:-1]
    v = engine.suffix(prefix_cache, ids, arm, logits_to_keep=len(answer))[0].float()
    if v.shape[0] != len(answer) or not torch.isfinite(v).all():
        raise FloatingPointError('report objective logits')
    return v.log_softmax(-1).gather(-1, torch.tensor(answer, device=v.device)[:, None]).squeeze(-1)

def optimize_group(engine, prefix_cache, suffix, arm, outputs, rewards, group_denominator, beta=0.02):
    if len(rewards) != len(outputs) or min(map(len, outputs)) < 1:
        raise ValueError('report group incomplete')
    reward = torch.tensor(rewards, dtype=torch.float32)
    if not torch.isfinite(reward).all():
        raise FloatingPointError('nonfinite reward')
    deviation = reward.std(unbiased=False)
    if deviation.item() < 1e-06:
        return []
    adv = (reward - reward.mean()) / (deviation + 1e-06)
    terms = []
    for ans, a in zip(outputs, adv.tolist(), strict=True):
        with torch.no_grad():
            ref = token_logps(engine, prefix_cache, suffix, ans, None)
        with engine.gradient_context():
            lp = token_logps(engine, prefix_cache, suffix, ans, arm)
            difference = ref - lp
            kl = (difference.exp() - difference - 1).mean()
            loss = (-a * lp.mean() + beta * kl) / group_denominator
            if not torch.isfinite(loss):
                raise FloatingPointError('report policy objective')
            loss.backward()
        terms.append(dict(advantage=a, kl=kl.item(), loss=loss.item(), tokens=len(ans)))
    return terms
