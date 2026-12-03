"""Frozen Muse and Ornith decoders with question-gated adapters."""
from contextlib import contextmanager, nullcontext
import copy
import hashlib
import json
from pathlib import Path
import torch
from torch import nn

def model_and_layers(weights):
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(weights, trust_remote_code=True)
    cls = getattr(transformers, cfg.architectures[0])
    model = cls.from_pretrained(weights, dtype=torch.bfloat16, device_map={'': 'cuda:0'}, trust_remote_code=True).eval()
    model.requires_grad_(False)
    text = getattr(cfg, 'text_config', cfg)
    stack = model.model.language_model.layers
    assert isinstance(stack, nn.ModuleList) and len(stack) == text.num_hidden_layers
    return (model, stack)

class Delta(nn.Module):

    def __init__(self, layer, r, alpha):
        super().__init__()
        p = layer.weight
        self.A = nn.Linear(layer.in_features, r, bias=False, device=p.device, dtype=torch.float32)
        self.B = nn.Linear(r, layer.out_features, bias=False, device=p.device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    def forward(self, x):
        return (self.B(self.A(x.float())) * self.scale).to(x.dtype)

class GatedEngine:

    def __init__(self, weights, role):
        self.model, self.layers = model_and_layers(weights)
        self.role = role
        self.adapters = {}
        self.active = None
        self.targets = {}
        self.hooks = []
        for layer_index, block in enumerate(self.layers):
            for name, module in block.named_modules():
                if not isinstance(module, nn.Linear):
                    continue
                attention = name.startswith(('self_attn.', 'linear_attn.'))
                mlp = name.startswith('mlp.') if role == 'muse' else name.startswith('mlp.shared_expert.')
                if not (attention or mlp):
                    continue
                key = f'layers.{layer_index}.{name}'
                self.targets[key] = module

                def hook(_, args, out, key=key):
                    if self.active is None:
                        return out
                    return out + self.adapters[self.active][key.replace('.', '__')](args[0])
                self.hooks.append(module.register_forward_hook(hook))
        if not self.targets or len({n.split('.')[1] for n in self.targets}) != len(self.layers):
            raise ValueError('incomplete decoder coverage')
        if role == 'ornith' and any(('.experts.' in n or '.mlp.gate' in n or 'shared_expert_gate' in n for n in self.targets)):
            raise ValueError('router/routed expert entered target set')
        self.device = next(self.model.parameters()).device

    def add_adapter(self, name, seed=1729, r=16, alpha=32):
        if name in self.adapters:
            raise ValueError('adapter exists')
        with torch.random.fork_rng(devices=[self.device] if self.device.type == 'cuda' else []):
            torch.manual_seed(seed)
            self.adapters[name] = nn.ModuleDict({key.replace('.', '__'): Delta(m, r, alpha) for key, m in self.targets.items()})

    @contextmanager
    def scope(self, name):
        if name is not None and name not in self.adapters:
            raise KeyError(name)
        old = self.active
        self.active = name
        try:
            yield
        finally:
            self.active = old

    @torch.no_grad()
    def prefix(self, ids, chunk=512):
        if not ids:
            raise ValueError('empty prefix')
        cache = None
        with self.scope(None):
            for start in range(0, len(ids), chunk):
                x = torch.tensor([ids[start:start + chunk]], device=self.device)
                result = self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                if cache is None or not torch.isfinite(result.logits).all():
                    raise FloatingPointError('non-finite adapter-off prefix')
        return cache

    def suffix(self, cache, ids, name=None, logits_to_keep=0):
        with self.scope(name):
            return self.model(input_ids=torch.as_tensor([ids], device=self.device), past_key_values=copy.deepcopy(cache), use_cache=True, logits_to_keep=logits_to_keep).logits

    def gradient_context(self):
        if self.role == 'ornith':
            return torch.autograd.graph.allow_mutation_on_saved_tensors()
        return nullcontext()

    def save(self, name, folder):
        from safetensors.torch import save_file
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        tensors = {n: p.detach().cpu().contiguous() for n, p in self.adapters[name].state_dict().items()}
        if not all((torch.isfinite(t).all() for t in tensors.values())):
            raise FloatingPointError(name)
        pending = folder / 'adapter.safetensors.part'
        save_file(tensors, pending)
        pending.replace(folder / 'adapter.safetensors')
        manifest = {'role': self.role, 'method': name, 'rank': 16, 'alpha': 32, 'targets': {k: list(v.weight.shape) for k, v in self.targets.items()}, 'parameters': sum((t.numel() for t in tensors.values())), 'sha256': hashlib.sha256((folder / 'adapter.safetensors').read_bytes()).hexdigest()}
        pending = folder / 'adapter.json.part'
        pending.write_text(json.dumps(manifest, indent=2) + '\n')
        pending.replace(folder / 'adapter.json')

    def gated_test(self, prefix, suffix):
        if not prefix or len(suffix) < 2:
            raise ValueError('nonempty run and question needed')
        base = torch.tensor([prefix + suffix], device=self.device)
        p = len(prefix)

        def direct(ids, name):
            with self.scope(name):
                return self.model(input_ids=ids, use_cache=False).logits.float()
        self.add_adapter('self_test')
        with torch.no_grad():
            reference = direct(base, None)
            closed_before = direct(base[:, :p], None)
            zero = direct(base, 'self_test')
        if not torch.equal(reference, zero):
            raise AssertionError('zero adapter differs')
        snap = self.prefix(prefix)
        opt = torch.optim.AdamW(self.adapters['self_test'].parameters(), lr=0.0001)
        with self.gradient_context():
            logits = self.suffix(snap, suffix[:-1], 'self_test')
            loss = torch.nn.functional.cross_entropy(logits[0, -1].float().unsqueeze(0), base[0, -1:])
            loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            closed_after = direct(base[:, :p], None)
            changed = self.suffix(snap, suffix, 'self_test').float()
            base_suffix = self.suffix(snap, suffix, None).float()
            after = direct(base, None)
        if not torch.equal(after, reference) or not torch.equal(closed_after, closed_before):
            raise AssertionError('base run logits changed')
        delta = (changed - base_suffix).abs().max().item()
        if not torch.isfinite(changed).all() or delta <= 0:
            raise AssertionError('suffix did not change')
        del self.adapters['self_test']
        return {'zero_adapter_all_logits_exact': True, 'adapter_off_all_logits_exact_after_step': True, 'gate_closed_all_prefix_logits_exact': True, 'question_max_abs_change': delta, 'loss': loss.item(), 'frozen_base_gradients': all((x.grad is None for x in self.model.parameters())), 'targets': {k: list(v.weight.shape) for k, v in self.targets.items()}}
