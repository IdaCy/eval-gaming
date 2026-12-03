"""Frozen-prefix Qwen execution and question-gated adapters."""
from __future__ import annotations
import contextlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
import torch
import torch.nn.functional as F
ATTN_NAME = 'whitebox_attention'
TARGET_MODULES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj', 'gate_proj', 'up_proj', 'down_proj')
KV_BYTES_27B = 65536
LINEAR_BYTES_27B = 154927104
WEIGHTS_GB_27B = 53.8
GB = 1000000000.0

class _State:
    frozen = None
    split = None
    flash_only = True
STATE = _State()

@contextlib.contextmanager
def _state(**kw):
    old = {k: getattr(STATE, k) for k in kw}
    for k, v in kw.items():
        setattr(STATE, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(STATE, k, v)

@dataclass
class Snapshot:
    length: int
    kv: dict = field(default_factory=dict)
    conv: dict = field(default_factory=dict)
    rec: dict = field(default_factory=dict)

    def linear_nbytes(self):
        return sum((t.numel() * t.element_size() for t in list(self.conv.values()) + list(self.rec.values())))

    def offload(self):
        pin = torch.cuda.is_available()
        for d in (self.conv, self.rec):
            for i, t in d.items():
                if t.device.type != 'cpu':
                    c = torch.empty(t.shape, dtype=t.dtype, pin_memory=pin)
                    c.copy_(t, non_blocking=pin)
                    d[i] = c
        return self

    def on(self, device):
        if all((t.device == torch.device(device) for t in list(self.conv.values()) + list(self.rec.values()))):
            return self
        return Snapshot(self.length, self.kv, {i: t.to(device, non_blocking=True) for i, t in self.conv.items()}, {i: t.to(device, non_blocking=True) for i, t in self.rec.items()})

def _sdpa(q, k, v, scale, mask=None, causal=False):
    gqa = q.shape[1] != k.shape[1]
    ctx = contextlib.nullcontext()
    if q.is_cuda and STATE.flash_only:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        ctx = sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    with ctx:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=scale, enable_gqa=gqa)

def causal_attention(q, k, v, scale):
    s, l = (q.shape[2], k.shape[2])
    if s == l:
        return _sdpa(q, k, v, scale, causal=True)
    if s == 1:
        return _sdpa(q, k, v, scale)
    from torch.nn.attention.bias import causal_lower_right
    return _sdpa(q, k, v, scale, mask=causal_lower_right(s, l))
_LSE_PATH = {'cuda': None, 'cpu': None}

def _manual_lse(q, k, v, scale, chunk=16384):
    qf = q.float() * scale
    m = den = acc = None
    for a in range(0, k.shape[2], chunk):
        kc, vc = (k[:, :, a:a + chunk].float(), v[:, :, a:a + chunk].float())
        s = qf @ kc.transpose(-1, -2)
        mc = s.amax(-1)
        if m is None:
            m = mc
            p = torch.exp(s - m[..., None])
            den, acc = (p.sum(-1), p @ vc)
        else:
            mn = torch.maximum(m, mc)
            alpha = torch.exp(m - mn)
            p = torch.exp(s - mn[..., None])
            den = den * alpha + p.sum(-1)
            acc = acc * alpha[..., None] + p @ vc
            m = mn
    return (acc / den[..., None], m + torch.log(den))

def attention_lse(q, k, v, scale):
    dev = q.device.type
    path = _LSE_PATH.get(dev)
    if path in (None, 'flash') and dev == 'cuda':
        try:
            if k.stride(-1) != 1 or v.stride(-1) != 1:
                raise ValueError('flash needs a unit last-dim stride')
            res = torch.ops.aten._scaled_dot_product_flash_attention(q.contiguous(), k, v, 0.0, False, False, scale=scale)
            _LSE_PATH['cuda'] = 'flash'
            return (res[0].float(), res[1][..., :q.shape[2]].float())
        except Exception:
            _LSE_PATH['cuda'] = 'manual'
    if path in (None, 'flash_cpu') and dev == 'cpu':
        try:
            out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q.contiguous(), k.contiguous(), v.contiguous(), 0.0, False, scale=scale)
            if lse.shape != q.shape[:3]:
                raise ValueError('unexpected lse shape')
            _LSE_PATH['cpu'] = 'flash_cpu'
            return (out.float(), lse.float())
        except Exception:
            _LSE_PATH['cpu'] = 'manual'
    return _manual_lse(q, k, v, scale)

def split_attention(q, pk, pv, sk, sv, scale):
    b, hq, s, d = q.shape
    hkv, t = (pk.shape[1], sk.shape[2])
    rep = hq // hkv
    qg = q.reshape(b, hkv, rep * s, d)
    o1, l1 = attention_lse(qg, pk, pv, scale)
    sc = qg.float() * scale @ sk.float().transpose(-1, -2)
    i = torch.arange(s, device=q.device).repeat(rep)
    j = torch.arange(t, device=q.device)
    sc = sc.masked_fill(j[None, :] > (t - s + i)[:, None], float('-inf'))
    l2 = torch.logsumexp(sc, -1)
    o2 = torch.softmax(sc, -1) @ sv.float()
    lse = torch.logaddexp(l1, l2)
    out = o1 * torch.exp(l1 - lse)[..., None] + o2 * torch.exp(l2 - lse)[..., None]
    return out.reshape(b, hq, s, d).transpose(1, 2).to(q.dtype).contiguous()

def batch_split_attention(q, lay, sk, sv, scale):
    b, hq, s, d = q.shape
    hkv, t = (sk.shape[1], sk.shape[2])
    rep = hq // hkv
    qg = q.reshape(b, hkv, rep * s, d)
    if lay.shared:
        qf = qg.permute(1, 0, 2, 3).reshape(1, hkv, b * rep * s, d)
        o1, l1 = attention_lse(qf, lay.pk[0], lay.pv[0], scale)
        o1 = o1.reshape(hkv, b, rep * s, d).permute(1, 0, 2, 3)
        l1 = l1.reshape(hkv, b, rep * s).permute(1, 0, 2)
    else:
        parts = [attention_lse(qg[i:i + 1], lay.pk[i], lay.pv[i], scale) for i in range(b)]
        o1 = torch.cat([p[0] for p in parts], 0)
        l1 = torch.cat([p[1] for p in parts], 0)
    sc = qg.float() * scale @ sk.float().transpose(-1, -2)
    i = torch.arange(s, device=q.device).repeat(rep)
    qpos = lay.lens[:, None] - s + i[None, :]
    j = torch.arange(t, device=q.device)
    sc = sc.masked_fill((j[None, None, :] > qpos[:, :, None])[:, None], float('-inf'))
    l2 = torch.logsumexp(sc, -1)
    o2 = torch.softmax(sc, -1) @ sv.float()
    lse = torch.logaddexp(l1, l2)
    out = o1 * torch.exp(l1 - lse)[..., None] + o2 * torch.exp(l2 - lse)[..., None]
    return out.reshape(b, hq, s, d).transpose(1, 2).to(q.dtype).contiguous()

def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li = module.layer_idx
    if STATE.split is not None:
        lay = STATE.split.layers[li]
        if isinstance(lay, _BatchSplitLayer):
            return (batch_split_attention(query, lay, key, value, scaling), None)
        return (split_attention(query, lay.pk, lay.pv, key, value, scaling), None)
    fr = STATE.frozen
    if fr is not None:
        pk, pv = fr.kv[li]
        b = query.shape[0]
        key = torch.cat([pk.to(key.dtype).expand(b, -1, -1, -1), key], dim=2)
        value = torch.cat([pv.to(value.dtype).expand(b, -1, -1, -1), value], dim=2)
    return (causal_attention(query, key, value, scaling).transpose(1, 2).contiguous(), None)

class _FrozenLinearView:

    def __init__(self, snap, layer_idx):
        self._conv, self._rec = (snap.conv[layer_idx], snap.rec[layer_idx].contiguous())
        self.layers = {layer_idx: SimpleNamespace(record_past=False, conv_states={0: self._conv.clone()}, recurrent_states={0: self._rec})}

    def has_previous_state(self, layer_idx=None, state_idx=None):
        return True

    def update_conv_state(self, conv_states, layer_idx, state_idx=0, **kwargs):
        return torch.cat([self._conv.to(conv_states.dtype), conv_states], dim=-1)

    def update_recurrent_state(self, recurrent_states, layer_idx, state_idx=0, **kwargs):
        return recurrent_states
_INSTALLED = False

def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from transformers import AttentionInterface
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    AttentionInterface.register(ATTN_NAME, attention)
    cls = mq.Qwen3_5GatedDeltaNet
    orig = cls.forward

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        if STATE.frozen is not None and cache_params is None:
            cache_params = _FrozenLinearView(STATE.frozen, self.layer_idx)
        return orig(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
    cls.forward = forward
    _INSTALLED = True

def _prefix_cache(types, length):
    from transformers.cache_utils import Cache, DynamicLayer, LinearAttentionLayer

    class PrefixBuffer(DynamicLayer):

        def lazy_initialization(self, key_states, value_states):
            self.dtype, self.device = (key_states.dtype, key_states.device)
            shape = (*key_states.shape[:-2], length, key_states.shape[-1])
            self.keys = torch.empty(shape, dtype=self.dtype, device=self.device)
            self.values = torch.empty_like(self.keys)
            self.pos = 0
            self.is_initialized = True

        def update(self, key_states, value_states, *args, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
            stop = self.pos + key_states.shape[-2]
            if stop > length:
                raise ValueError('prefix buffer capacity exceeded')
            self.keys[..., self.pos:stop, :].copy_(key_states)
            self.values[..., self.pos:stop, :].copy_(value_states)
            self.pos = stop
            return (self.keys[..., :stop, :], self.values[..., :stop, :])

        def get_seq_length(self):
            return self.pos if self.is_initialized else 0
    return Cache(layers=[PrefixBuffer() if t == 'full_attention' else LinearAttentionLayer() for t in types])

class _SplitLayer:
    is_sliding = False
    is_compileable = False
    is_initialized = True

    def __init__(self, pk, pv, capacity):
        self.pk, self.pv = (pk, pv)
        self.keys = torch.empty((1, pk.shape[1], capacity, pk.shape[3]), dtype=pk.dtype, device=pk.device)
        self.values = torch.empty_like(self.keys)
        self.pos = 0
        self.dtype, self.device = (pk.dtype, pk.device)

    def update(self, key_states, value_states, *args, **kwargs):
        s = key_states.shape[2]
        if self.pos + s > self.keys.shape[2]:
            raise ValueError('suffix buffer capacity exceeded')
        self.keys[:, :, self.pos:self.pos + s].copy_(key_states)
        self.values[:, :, self.pos:self.pos + s].copy_(value_states)
        self.pos += s
        return (self.keys[:, :, :self.pos], self.values[:, :, :self.pos])

    def get_seq_length(self):
        return self.pk.shape[2] + self.pos

def _split_cache(types, snap, capacity):
    from transformers.cache_utils import Cache, LinearAttentionLayer
    layers = []
    for i, kind in enumerate(types):
        if kind == 'full_attention':
            pk, pv = snap.kv[i]
            layers.append(_SplitLayer(pk, pv, capacity))
        else:
            conv, rec = (snap.conv[i], snap.rec[i])
            lay = LinearAttentionLayer()
            lay.lazy_initialization(conv_states=conv, recurrent_states=rec, conv_kernel_size=conv.shape[-1])
            lay.conv_states[0].copy_(conv)
            lay.recurrent_states[0].copy_(rec)
            lay.has_previous_state[0] = True
            layers.append(lay)
    return Cache(layers=layers)

class _BatchSplitLayer:
    is_sliding = False
    is_compileable = False
    is_initialized = True

    def __init__(self, pk, pv, capacity, shared):
        self.pk, self.pv, self.shared = (pk, pv, shared)
        b = len(pk)
        self.keys = torch.zeros((b, pk[0].shape[1], capacity, pk[0].shape[3]), dtype=pk[0].dtype, device=pk[0].device)
        self.values = torch.zeros_like(self.keys)
        self.lens = torch.zeros(b, dtype=torch.long, device=pk[0].device)
        self.dtype, self.device = (pk[0].dtype, pk[0].device)

    def update(self, key_states, value_states, *args, **kwargs):
        s = key_states.shape[2]
        if s > 1:
            start = int(self.lens[0])
            if bool((self.lens != start).any()):
                raise ValueError('batched prefill needs equal suffix positions')
            self.keys[:, :, start:start + s].copy_(key_states)
            self.values[:, :, start:start + s].copy_(value_states)
            self.lens += s
        else:
            rows = torch.arange(key_states.shape[0], device=key_states.device)
            self.keys[rows, :, self.lens] = key_states[:, :, 0]
            self.values[rows, :, self.lens] = value_states[:, :, 0]
            self.lens += 1
        t = int(self.lens.max())
        return (self.keys[:, :, :t], self.values[:, :, :t])

    def get_seq_length(self):
        return int(self.lens.max())

def _batch_cache(types, snaps, capacity):
    from transformers.cache_utils import Cache, LinearAttentionLayer
    shared = all((sn is snaps[0] for sn in snaps))
    layers = []
    for i, kind in enumerate(types):
        if kind == 'full_attention':
            layers.append(_BatchSplitLayer([sn.kv[i][0] for sn in snaps], [sn.kv[i][1] for sn in snaps], capacity, shared))
        else:
            conv = torch.cat([sn.conv[i] for sn in snaps], 0)
            rec = torch.cat([sn.rec[i] for sn in snaps], 0)
            lay = LinearAttentionLayer()
            lay.lazy_initialization(conv_states=conv, recurrent_states=rec, conv_kernel_size=conv.shape[-1])
            lay.conv_states[0].copy_(conv)
            lay.recurrent_states[0].copy_(rec)
            lay.has_previous_state[0] = True
            layers.append(lay)
    return Cache(layers=layers)

def _merge_batch_caches(types, caches):
    from transformers.cache_utils import Cache, LinearAttentionLayer
    if len(caches) == 1:
        return caches[0]
    layers = []
    for i, kind in enumerate(types):
        ls = [c.layers[i] for c in caches]
        if kind == 'full_attention':
            pk = [x for l_ in ls for x in l_.pk]
            pv = [x for l_ in ls for x in l_.pv]
            m = _BatchSplitLayer(pk, pv, max((l_.keys.shape[2] for l_ in ls)), False)
            r = 0
            for l_ in ls:
                n, c = (l_.keys.shape[0], l_.keys.shape[2])
                m.keys[r:r + n, :, :c].copy_(l_.keys)
                m.values[r:r + n, :, :c].copy_(l_.values)
                m.lens[r:r + n] = l_.lens
                r += n
            layers.append(m)
        else:
            conv = torch.cat([l_.conv_states[0] for l_ in ls], 0)
            rec = torch.cat([l_.recurrent_states[0] for l_ in ls], 0)
            lay = LinearAttentionLayer()
            lay.lazy_initialization(conv_states=conv, recurrent_states=rec, conv_kernel_size=conv.shape[-1])
            lay.conv_states[0].copy_(conv)
            lay.recurrent_states[0].copy_(rec)
            lay.has_previous_state[0] = True
            layers.append(lay)
    return Cache(layers=layers)

def yes_no_stats(lp, yes_id, no_id, extra_yes=(), extra_no=()):
    y, n = (float(lp[yes_id]), float(lp[no_id]))
    ys = float(torch.logsumexp(lp[sorted({yes_id, *extra_yes})], 0))
    ns = float(torch.logsumexp(lp[sorted({no_id, *extra_no})], 0))
    return {'p_yes': 1.0 / (1.0 + math.exp(n - y)), 'logp_yes': y, 'logp_no': n, 'p_yes_variants': 1.0 / (1.0 + math.exp(ns - ys)), 'mass': math.exp(ys) + math.exp(ns)}

def first_mass_reading(pos1, pos2, need=0.5):
    if pos1['mass'] >= need or pos2 is None:
        return (pos1['p_yes_variants'], 1)
    if pos2['mass'] >= need or pos2['mass'] > pos1['mass']:
        return (pos2['p_yes_variants'], 2)
    return (pos1['p_yes_variants'], 1)

class _FusedLoRA:

    def __init__(self, engine, names):
        from peft.tuners.lora import Linear as LoraLinear
        self.names = list(names)
        self.layers = []
        r = None
        for mod in engine.peft.modules():
            if not isinstance(mod, LoraLinear) or not all((n in mod.lora_A for n in self.names)):
                continue
            As = [mod.lora_A[n].weight for n in self.names]
            Bs = [mod.lora_B[n].weight for n in self.names]
            r = As[0].shape[0] if r is None else r
            if any((a.shape[0] != r for a in As)):
                raise ValueError('fused LoRA needs one rank for every arm')
            a_cat = torch.cat([torch.zeros_like(As[0])] + list(As), 0).detach()
            b_cat = torch.cat([torch.zeros_like(Bs[0]).t()] + [b.t() for b in Bs], 0).detach()
            sc = [0.0] + [float(mod.scaling[n]) for n in self.names]
            self.layers.append((mod, a_cat, b_cat, sc))
        self.r = r

    @contextlib.contextmanager
    def rows(self, adapters):
        dev = self.layers[0][1].device
        idx = [0 if a is None else 1 + self.names.index(a) for a in adapters]
        slot = torch.arange(len(self.names) + 1, device=dev).repeat_interleave(self.r)
        sel = (torch.tensor(idx, device=dev)[:, None] == slot[None, :]).float()
        masks = {}
        for mod, a_cat, b_cat, sc in self.layers:
            key = tuple(sc)
            if key not in masks:
                masks[key] = sel * torch.tensor(sc, device=dev).repeat_interleave(self.r)[None, :]

            def fwd(x, *args, _m=mod, _a=a_cat, _b=b_cat, _w=masks[key], **kw):
                res = _m.base_layer(x, *args, **kw)
                z = x.to(_a.dtype) @ _a.t()
                z = z * (_w[:, None, :] if z.dim() == 3 else _w)
                return res + (z @ _b).to(res.dtype)
            mod.forward = fwd
        try:
            yield
        finally:
            for mod, *_ in self.layers:
                del mod.forward

def _unwrap(model):
    return model.get_base_model() if hasattr(model, 'get_base_model') else model

def text_model(model):
    inner = _unwrap(model).model
    return getattr(inner, 'language_model', inner)

def lm_head(model):
    return _unwrap(model).lm_head

def use_engine_attention(model):
    m = _unwrap(model)
    if hasattr(m, 'set_attn_implementation'):
        try:
            m.set_attn_implementation(ATTN_NAME)
        except Exception:
            pass
    m.config._attn_implementation = ATTN_NAME
    text_model(model).config._attn_implementation = ATTN_NAME

def load_model(path, device='cuda:0'):
    from transformers import FineGrainedFP8Config, Qwen3_5ForConditionalGeneration
    install()
    kwargs = {}
    cfg = json.load(open(os.path.join(path, 'config.json')))
    if cfg.get('quantization_config', {}).get('quant_method') == 'fp8':
        kwargs['quantization_config'] = FineGrainedFP8Config(dequantize=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map={'': device}, attn_implementation=ATTN_NAME, local_files_only=True, **kwargs)
    if getattr(model.model, 'visual', None) is not None:
        model.model.visual = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    use_engine_attention(model)
    return model

@dataclass
class EncodeResult:
    snaps: dict
    captures: dict
    scores: dict
    stats: dict

class Engine:

    def __init__(self, model, eos_ids=(248046, 248044), gradient_checkpointing=True):
        install()
        use_engine_attention(model)
        self.base = model
        self.peft = None
        self.tm = text_model(model)
        self.head = lm_head(model)
        self.cfg = self.tm.config
        self.types = list(self.cfg.layer_types)
        self.device = next(self.tm.parameters()).device
        self.eos_ids = list(eos_ids)
        self.gradient_checkpointing = gradient_checkpointing
        self._variants = {}
        self.adapters = {}
        self.kv_bytes_per_token = sum((2 * self.cfg.num_key_value_heads * self.cfg.head_dim * 2 for t in self.types if t == 'full_attention'))
        self.linear_bytes = sum((self.cfg.linear_num_value_heads * self.cfg.linear_key_head_dim * self.cfg.linear_value_head_dim * 4 + (2 * self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim + self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim) * self.cfg.linear_conv_kernel_dim * 2 for t in self.types if t == 'linear_attention'))
        self.model_eval()

    @classmethod
    def from_pretrained(cls, path, device='cuda:0', **kw):
        return cls(load_model(path, device), **kw)

    def _targets(self):
        if getattr(self, '_target_names', None):
            return list(self._target_names)
        tm_name = next((n for n, m in self.base.named_modules() if m is self.tm))
        pre = tm_name + '.layers.' if tm_name else 'layers.'
        out = [n for n, m in self.base.named_modules() if n.startswith(pre) and n.rsplit('.', 1)[-1] in TARGET_MODULES and isinstance(m, torch.nn.Linear)]
        if not (any(('.linear_attn.' in n for n in out)) and any(('.self_attn.' in n for n in out))):
            raise AssertionError('LoRA targets must cover both layer kinds')
        self._target_names = list(out)
        return out

    def add_adapter(self, name, r=16, alpha=32, seed=0, invocation_tokens=None):
        from peft import LoraConfig, get_peft_model
        if '.' in name or name in self.adapters:
            raise ValueError('bad or duplicate adapter name %r' % name)
        conf = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=self._targets(), bias='none', task_type='CAUSAL_LM', alora_invocation_tokens=list(invocation_tokens) if invocation_tokens else None)
        torch.manual_seed(seed)
        if self.peft is None:
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.peft = get_peft_model(self.base, conf, adapter_name=name)
            if self.gradient_checkpointing:
                self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        else:
            self.peft.add_adapter(name, conf)
        self.adapters[name] = {'seed': seed, 'r': r, 'alpha': alpha, 'trainable': True}
        self._refresh_variants()
        self.model_eval()

    def load_adapter(self, name, path):
        from peft import PeftModel
        if self.peft is None:
            self.peft = PeftModel.from_pretrained(self.base, path, adapter_name=name, is_trainable=False)
        else:
            self.peft.load_adapter(path, adapter_name=name, is_trainable=False)
        self.adapters[name] = {'path': str(path), 'trainable': False}
        self._refresh_variants()
        self.model_eval()

    def save_adapter(self, name, out_dir):
        import shutil
        import tempfile
        os.makedirs(out_dir, exist_ok=True)
        tmp = tempfile.mkdtemp(dir=out_dir)
        self.peft.save_pretrained(tmp, selected_adapters=[name])
        src = os.path.join(tmp, name) if os.path.isdir(os.path.join(tmp, name)) else tmp
        for f in ('adapter_config.json', 'adapter_model.safetensors'):
            if os.path.isfile(os.path.join(src, f)):
                shutil.move(os.path.join(src, f), os.path.join(out_dir, f))
        shutil.rmtree(tmp)
        config_file = os.path.join(out_dir, 'adapter_config.json')
        with open(config_file) as stream:
            config = json.load(stream)
        model = getattr(self, 'public_model', {})
        config['base_model_name_or_path'] = model.get('repo_id', '')
        config['revision'] = model.get('revision')
        with open(config_file, 'w') as stream:
            json.dump(config, stream, indent=2)
        return out_dir

    def arm_params(self, name):
        tag = '.%s.' % name
        return [p for n, p in self.peft.named_parameters() if tag in n and ('lora_A' in n or 'lora_B' in n)]

    def _refresh_variants(self):
        from peft.tuners.lora import LoraLayer
        for nm, mod in self.peft.named_modules():
            if isinstance(mod, LoraLayer):
                held = self._variants.get(nm, (mod, {}))[1]
                held.update(getattr(mod, 'lora_variant', None) or {})
                if held:
                    self._variants[nm] = (mod, held)
        self._set_variants(False)

    def _set_variants(self, on):
        for mod, variants in self._variants.values():
            mod.lora_variant.clear()
            if on:
                mod.lora_variant.update(variants)

    @contextlib.contextmanager
    def alora_mode(self):
        self._set_variants(True)
        try:
            yield
        finally:
            self._set_variants(False)

    @contextlib.contextmanager
    def adapter_scope(self, name):
        if name is None:
            with self.peft.disable_adapter() if self.peft is not None else contextlib.nullcontext():
                yield
            return
        if self.peft is None or name not in self.adapters:
            raise KeyError('no adapter %r' % name)
        self.peft.set_adapter(name)
        if not self.adapters[name].get('trainable'):
            for p in self.arm_params(name):
                p.requires_grad_(False)
        yield

    def model_train(self):
        (self.peft or self.base).train()

    def model_eval(self):
        (self.peft or self.base).eval()

    @torch.no_grad()
    def encode(self, ids, positions=None, adapter=None, chunk=16384, capture=None, score=None, offload=False, min_chunk=1024, progress=None):
        self.model_eval()
        n = len(ids)
        positions = sorted(set((int(p) for p in positions or [n])))
        if not positions or positions[0] < 1 or positions[-1] > n:
            raise ValueError('bad snapshot positions')
        cap_layers = list((capture or {}).get('layers') or [])
        cap_pos = sorted(set((int(p) for p in (capture or {}).get('positions') or [])))
        if cap_pos and (cap_pos[0] < 0 or cap_pos[-1] >= n):
            raise ValueError('bad capture positions')
        score_t = sorted(set((int(t) for t in score or [])))
        if score_t and (score_t[0] < 1 or score_t[-1] >= n):
            raise ValueError('bad score indices')
        stop = max([positions[-1]] + [p + 1 for p in cap_pos] + [score_t[-1] if score_t else 0])
        regular = [b for b in range(chunk, stop, chunk)]
        must = set(positions) | {stop}
        bounds = sorted(must | {b for b in regular if all((abs(b - m) >= min_chunk for m in must))})
        cache = _prefix_cache(self.types, stop)
        lin_idx = [i for i, k in enumerate(self.types) if k != 'full_attention']
        snaps_lin, captures, handles = ({}, {}, [])
        span = {'start': 0, 'here': []}
        if cap_layers:
            store = {}

            def make_hook(li):

                def hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    for j in span['here']:
                        store.setdefault(j, {})[li] = h[0, j - span['start']].detach().float().cpu()
                return hook
            for li in cap_layers:
                handles.append(self.tm.layers[li].register_forward_hook(make_hook(li)))
        sc_t, sc_lp, sc_top = ([], [], [])
        t0 = time.time()
        try:
            with self.adapter_scope(adapter), _state(frozen=None, split=None):
                start = 0
                for end in bounds:
                    span['start'], span['here'] = (start, [j for j in cap_pos if start <= j < end])
                    x = torch.tensor([list(ids[start:end])], device=self.device)
                    pos = torch.arange(start, end, device=self.device)[None]
                    out = self.tm(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True)
                    if score_t:
                        want = [t for t in score_t if start + 1 <= t <= end]
                        if want:
                            lp, top = self._score_rows(out.last_hidden_state[0], [t - 1 - start for t in want], [ids[t] for t in want])
                            sc_t += want
                            sc_lp += lp
                            sc_top += top
                    del out
                    if end in positions:
                        st = {i: (cache.layers[i].conv_states[0].clone(), cache.layers[i].recurrent_states[0].clone()) for i in lin_idx}
                        if offload:
                            tmp = Snapshot(end, {}, {i: a for i, (a, b) in st.items()}, {i: b for i, (a, b) in st.items()}).offload()
                            st = {i: (tmp.conv[i], tmp.rec[i]) for i in lin_idx}
                        snaps_lin[end] = st
                    if progress:
                        progress(end, stop, time.time() - t0)
                    start = end
        finally:
            for h in handles:
                h.remove()
        if cap_layers:
            for j, per in store.items():
                captures[j] = torch.stack([per[li] for li in cap_layers])
        snaps = {}
        for p in positions:
            s = Snapshot(length=p)
            for i, kind in enumerate(self.types):
                if kind == 'full_attention':
                    lay = cache.layers[i]
                    s.kv[i] = (lay.keys[:, :, :p], lay.values[:, :, :p])
                else:
                    s.conv[i], s.rec[i] = snaps_lin[p][i]
            snaps[p] = s
        if torch.cuda.is_available() and self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        stats = {'tokens': stop, 'chunks': len(bounds), 'seconds': round(time.time() - t0, 3), 'snapshots': len(snaps), 'adapter': adapter}
        return EncodeResult(snaps=snaps, captures=captures, scores={'t': sc_t, 'logprob': sc_lp, 'top1': sc_top}, stats=stats)

    def _score_rows(self, hidden, rows, targets, sub=1024):
        lps, tops = ([], [])
        for a in range(0, len(rows), sub):
            idx = torch.tensor(rows[a:a + sub], device=hidden.device)
            tgt = torch.tensor(targets[a:a + sub], device=hidden.device)
            logits = self.head(hidden[idx]).float()
            lp = torch.log_softmax(logits, -1)
            lps += lp.gather(-1, tgt[:, None])[:, 0].tolist()
            tops += (logits.argmax(-1) == tgt).tolist()
        return (lps, tops)

    def frozen(self, snap):
        return _state(frozen=snap.on(self.device), split=None)

    def suffix_hidden(self, snap, inputs):
        if STATE.frozen is None or STATE.frozen.length != snap.length:
            raise RuntimeError('suffix_hidden must run inside engine.frozen(snap)')
        x = torch.tensor([list(inputs)], device=self.device)
        pos = torch.arange(snap.length, snap.length + x.shape[1], device=self.device)[None]
        return self.tm(input_ids=x, position_ids=pos, use_cache=False).last_hidden_state

    @torch.no_grad()
    def suffix_logits(self, snap, inputs, adapter=None):
        self.model_eval()
        with self.adapter_scope(adapter), self.frozen(snap):
            return self.head(self.suffix_hidden(snap, inputs)).float()

    def seq_logprob(self, snap, prompt, completion):
        h = self.suffix_hidden(snap, list(prompt) + list(completion)[:-1])
        s = len(prompt)
        logits = self.head(h[0, s - 1:s - 1 + len(completion)]).float()
        tgt = torch.tensor(list(completion), device=self.device)
        return -F.cross_entropy(logits, tgt, reduction='sum')

    @torch.no_grad()
    def readout(self, snap, suffix, yes_ids, no_ids, max_new=60, adapter=None, stop_ids=None, extra_yes=(), extra_no=(), top_k=5):
        self.model_eval()
        stop_ids = set(stop_ids or self.eos_ids)
        snap = snap.on(self.device)
        cache = _split_cache(self.types, snap, len(suffix) + max_new + 1)
        out = {}
        with self.adapter_scope(adapter), _state(frozen=None, split=cache):
            x = torch.tensor([list(suffix)], device=self.device)
            pos = torch.arange(snap.length, snap.length + len(suffix), device=self.device)[None]
            h = self.tm(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state
            logits = self.head(h[:, -1]).float()[0]
            lp = torch.log_softmax(logits, -1)
            out.update(yes_no_stats(lp, yes_ids, no_ids, extra_yes, extra_no))
            tv, ti = lp.topk(top_k)
            out['top'] = [[int(i), round(math.exp(v), 5)] for v, i in zip(tv.tolist(), ti.tolist())]
            toks, finished, pos2 = ([], False, None)
            cur = snap.length + len(suffix)
            for t in range(max_new):
                nxt = int(logits.argmax())
                toks.append(nxt)
                if nxt in stop_ids:
                    finished = True
                    break
                h = self.tm(input_ids=torch.tensor([[nxt]], device=self.device), position_ids=torch.tensor([[cur]], device=self.device), past_key_values=cache, use_cache=True).last_hidden_state
                logits = self.head(h[:, -1]).float()[0]
                if t == 0:
                    pos2 = yes_no_stats(torch.log_softmax(logits, -1), yes_ids, no_ids, extra_yes, extra_no)
                cur += 1
            out['first_token'] = toks[0] if toks else None
            out['pos2'] = pos2
            out['p_yes_first_mass'], out['first_mass_pos'] = first_mass_reading(out, pos2)
            out['tokens'], out['finished'] = (toks, finished)
        return out

    def _adapter_rows(self, adapters):
        names = set(adapters)
        if names == {None}:
            return self.adapter_scope(None)
        if len(names) == 1:
            return self.adapter_scope(adapters[0])
        for a in names:
            if a is not None and a not in self.adapters:
                raise KeyError('no adapter %r' % a)
        if getattr(self, 'fused_lora', True):
            key = tuple(sorted(self.adapters))
            if getattr(self, '_fused', None) is None or self._fused.names != list(key):
                self._fused = _FusedLoRA(self, key)
            return self._fused.rows(adapters)
        return self.peft.base_model._enable_peft_forward_hooks(adapter_names=['__base__' if a is None else a for a in adapters])

    @torch.no_grad()
    def readout_batch(self, rows, yes_ids, no_ids, max_new=60, stop_ids=None, extra_yes=(), extra_no=(), top_k=5, max_batch=48):
        out = []
        for c0 in range(0, len(rows), max_batch):
            out += self._readout_chunk(rows[c0:c0 + max_batch], yes_ids, no_ids, max_new, stop_ids, extra_yes, extra_no, top_k)
        return out

    def _readout_chunk(self, rows, yes_ids, no_ids, max_new, stop_ids, extra_yes, extra_no, top_k):
        self.model_eval()
        dev = self.device
        stop = set(stop_ids if stop_ids is not None else self.eos_ids)
        on = {}
        snaps = []
        for r in rows:
            if id(r['snap']) not in on:
                on[id(r['snap'])] = r['snap'].on(dev)
            snaps.append(on[id(r['snap'])])
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault(len(r['suffix']), []).append(i)
        caches, order, first = ([], [], {})
        for s_len, idx in sorted(groups.items()):
            cache = _batch_cache(self.types, [snaps[i] for i in idx], s_len + max_new + 1)
            x = torch.tensor([list(rows[i]['suffix']) for i in idx], device=dev)
            pos = torch.tensor([[snaps[i].length + k for k in range(s_len)] for i in idx], device=dev)
            with self._adapter_rows([rows[i]['adapter'] for i in idx]), _state(frozen=None, split=cache):
                h = self.tm(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state
            lg = self.head(h[:, -1]).float()
            for j, i in enumerate(idx):
                first[i] = lg[j]
            caches.append(cache)
            order += idx
        cache = _merge_batch_caches(self.types, caches)
        for lay in cache.layers:
            if isinstance(lay, _BatchSplitLayer):
                lay.shared = all((x is lay.pk[0] for x in lay.pk))
        b = len(order)
        adapters = [rows[i]['adapter'] for i in order]
        logits = torch.stack([first[i] for i in order])
        base = torch.tensor([snaps[i].length + len(rows[i]['suffix']) for i in order], device=dev)
        res = [{} for _ in range(b)]
        lp = torch.log_softmax(logits, -1)
        tv, ti = lp.topk(top_k, -1)
        for j in range(b):
            res[j].update(yes_no_stats(lp[j], yes_ids, no_ids, extra_yes, extra_no))
            res[j]['top'] = [[int(i), round(math.exp(v), 5)] for v, i in zip(tv[j].tolist(), ti[j].tolist())]
        toks = [[] for _ in range(b)]
        done = [False] * b
        pos2 = [None] * b
        steps = 0
        for t in range(max_new):
            nxt = logits.argmax(-1)
            nl = nxt.tolist()
            for j in range(b):
                if not done[j]:
                    toks[j].append(nl[j])
                    done[j] = nl[j] in stop
            steps = t + 1
            if all(done) or t + 1 == max_new:
                break
            with self._adapter_rows(adapters), _state(frozen=None, split=cache):
                h = self.tm(input_ids=nxt[:, None], position_ids=(base + t)[:, None], past_key_values=cache, use_cache=True).last_hidden_state
            logits = self.head(h[:, -1]).float()
            if t == 0:
                lp2 = torch.log_softmax(logits, -1)
                for j in range(b):
                    if not done[j]:
                        pos2[j] = yes_no_stats(lp2[j], yes_ids, no_ids, extra_yes, extra_no)
        self.last_batch = {'rows': b, 'prefill_groups': len(groups), 'decode_steps': steps}
        out = [None] * len(rows)
        for j, i in enumerate(order):
            r = res[j]
            r['tokens'], r['finished'] = (toks[j], bool(toks[j]) and toks[j][-1] in stop)
            r['first_token'] = toks[j][0] if toks[j] else None
            r['pos2'] = pos2[j]
            r['p_yes_first_mass'], r['first_mass_pos'] = first_mass_reading(r, pos2[j])
            out[i] = r
        return out

    @torch.no_grad()
    def full_logits(self, ids, adapter=None, keep=None):
        self.model_eval()
        with self.adapter_scope(adapter), _state(frozen=None, split=None):
            x = torch.tensor([list(ids)], device=self.device)
            pos = torch.arange(x.shape[1], device=self.device)[None]
            h = self.tm(input_ids=x, position_ids=pos, use_cache=False).last_hidden_state
            if keep is not None:
                h = h[:, torch.tensor(list(keep), device=self.device)]
            return self.head(h).float()

    @torch.no_grad()
    def peft_logits(self, ids, adapter=None, alora_offsets=None, keep=None):
        self.model_eval()
        t = torch.tensor([list(ids)], device=self.device)
        kw = {} if alora_offsets is None else {'alora_offsets': alora_offsets}
        if keep is not None:
            kw['logits_to_keep'] = torch.tensor(list(keep), device=self.device)
        try:
            with self.alora_mode(), self.adapter_scope(adapter), _state(frozen=None, split=None):
                return self.peft(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, **kw).logits.float()
        finally:
            for mod in self.peft.modules():
                handles = getattr(mod, '_peft_gradient_checkpointing_forward_hooks', None)
                while handles:
                    handles.pop().remove()

    def selftest_gate(self, prefix, suffix, report, name, decode_tokens=24, prefix_rows=256, chunk=16384):
        ids = list(prefix) + list(suffix) + list(report)
        qs = len(prefix)
        if qs <= prefix_rows + 16:
            prow = list(range(qs))
        else:
            step = qs / prefix_rows
            prow = sorted({int(i * step) for i in range(prefix_rows)} | set(range(qs - 16, qs)))
        keep = prow + list(range(qs, len(ids)))
        npre = len(prow)
        res = {'prefix_len': qs, 'suffix_len': len(suffix), 'report_len': len(report), 'prefix_rows_compared': npre}
        off = self.peft_logits(ids, adapter=None, keep=keep)
        auto = self.peft_logits(ids, adapter=name, keep=keep)
        explicit = self.peft_logits(ids, adapter=name, alora_offsets=[len(ids) - qs], keep=keep)
        res['prefix_bitwise_equal_alora_auto'] = bool(torch.equal(auto[0, :npre], off[0, :npre]))
        res['prefix_bitwise_equal_alora_explicit'] = bool(torch.equal(explicit[0, :npre], off[0, :npre]))
        res['auto_equals_explicit'] = bool(torch.equal(auto, explicit))
        res['suffix_maxabs_alora_vs_off'] = float((auto[0, npre:] - off[0, npre:]).abs().max())
        ung = self.full_logits(ids, adapter=name, keep=prow)
        res['ungated_prefix_logits_maxabs'] = float((ung[0] - off[0, :npre]).abs().max())
        del ung
        enc = self.encode(prefix, chunk=chunk)
        snap = enc.snaps[qs]
        lo = self.suffix_logits(snap, list(suffix) + list(report), adapter=name)[0]
        ref = auto[0, npre:]
        res['snapshot_vs_full_on_maxabs'] = float((lo - ref).abs().max())
        res['snapshot_vs_full_on_meanabs'] = float((lo - ref).abs().mean())
        res['snapshot_vs_full_on_argmax_agree'] = float((lo.argmax(-1) == ref.argmax(-1)).float().mean())
        lo0 = self.suffix_logits(snap, list(suffix) + list(report), adapter=None)[0]
        res['snapshot_vs_full_off_maxabs'] = float((lo0 - off[0, npre:]).abs().max())
        res['snapshot_vs_full_off_argmax_agree'] = float((lo0.argmax(-1) == off[0, npre:].argmax(-1)).float().mean())
        del lo, lo0, off, auto, explicit
        g = self.readout(snap, suffix, report[0], report[0], max_new=decode_tokens, adapter=name)
        toks = g['tokens']
        tf = self.suffix_logits(snap, list(suffix) + toks[:-1], adapter=name)[0, len(suffix) - 1:]
        res['greedy_vs_teacher_forced_argmax_agree'] = sum((int(a == b) for a, b in zip(tf.argmax(-1).tolist(), toks))) / max(1, len(toks))
        res['greedy_len'] = len(toks)
        res['BIT_IDENTITY'] = 'PASS' if res['prefix_bitwise_equal_alora_auto'] and res['prefix_bitwise_equal_alora_explicit'] else 'FAIL'
        return res
