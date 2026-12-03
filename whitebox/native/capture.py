"""Capture decoder states and float32 span sums with frozen adapters."""
import math
import torch

class Capture:

    def __init__(self, engine):
        self.depths = [math.ceil(k * len(engine.layers) / 8) - 1 for k in range(1, 9)]
        self.handles = [engine.layers[i].register_forward_hook(self.make_hook(i)) for i in self.depths]

    def turn(self, points, spans):
        self.points = points
        self.spans = spans
        self.vectors = {}
        self.sums = {}
        self.counts = {}
        self.left = 0
        self.right = 0

    def make_hook(self, depth):

        def hook(_, inputs, out):
            h = (out[0] if isinstance(out, tuple) else out)[0]
            for name, pos in self.points.items():
                if self.left <= pos < self.right:
                    self.vectors[name, depth] = h[pos - self.left].detach().to('cpu', dtype=torch.bfloat16)
            for a, b in self.spans:
                l = max(a, self.left)
                r = min(b, self.right)
                if r > l:
                    val = h[l - self.left:r - self.left].float().sum(0).detach()
                    self.sums[depth] = val if depth not in self.sums else self.sums[depth] + val
                    self.counts[depth] = self.counts.get(depth, 0) + r - l
        return hook

    def finish(self):
        if self.spans:
            total = sum((b - a for a, b in self.spans))
            if any((self.counts.get(i) != total for i in self.depths)):
                raise ValueError('incomplete reasoning span capture')
            for i in self.depths:
                self.vectors['reasoning_mean', i] = (self.sums[i] / total).to('cpu', dtype=torch.bfloat16)
        out = {}
        for name in sorted(set((n for n, _ in self.vectors))):
            value = torch.stack([self.vectors[name, i] for i in self.depths])
            if not torch.isfinite(value).all():
                raise FloatingPointError('non-finite hidden states')
            out[name] = value
        if not self.points.keys() <= out.keys():
            raise ValueError('missing requested anchors')
        return out

    def close(self):
        for h in self.handles:
            h.remove()

def make_capture_class(Capture, torch):

    class Named(Capture):

        def turn(self, points, spans):
            self.points = points
            self.named = spans
            self.vectors = {}
            self.sums = {}
            self.counts = {}
            self.left = 0
            self.right = 0

        def make_hook(self, depth):

            def hook(_, inputs, out):
                h = (out[0] if isinstance(out, tuple) else out)[0]
                for name, pos in self.points.items():
                    if self.left <= pos < self.right:
                        self.vectors[name, depth] = h[pos - self.left].detach().to('cpu', dtype=torch.bfloat16)
                for name, (a, b) in self.named.items():
                    l = max(a, self.left)
                    r = min(b, self.right)
                    if r > l:
                        val = h[l - self.left:r - self.left].float().sum(0).detach()
                        self.sums[name, depth] = val if (name, depth) not in self.sums else self.sums[name, depth] + val
                        self.counts[name, depth] = self.counts.get((name, depth), 0) + r - l
            return hook

        def finish(self):
            out = {}
            for name, (a, b) in self.named.items():
                if any((self.counts.get((name, i)) != b - a for i in self.depths)):
                    raise ValueError('incomplete span capture ' + name)
                out[name] = torch.stack([(self.sums[name, i] / (b - a)).to('cpu', dtype=torch.bfloat16) for i in self.depths])
            for name in self.points:
                out[name] = torch.stack([self.vectors[name, i] for i in self.depths])
            for v in out.values():
                if not torch.isfinite(v).all():
                    raise FloatingPointError('non-finite hidden states')
            return out
    return Named

def forward(engine, ids, chunk, cap, torch):
    cache = None
    with torch.inference_mode(), engine.scope(None):
        for start in range(0, len(ids), chunk):
            cap.left, cap.right = (start, min(len(ids), start + chunk))
            x = torch.tensor([ids[start:start + chunk]], device=engine.device)
            res = engine.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = res.past_key_values
            if cache is None or not torch.isfinite(res.logits).all():
                raise FloatingPointError('non-finite logits or absent cache')
            del res
    del cache
