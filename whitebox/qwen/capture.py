"""Capture run anchors and means of reasoning spans."""
import numpy as np
from .layout import TOOL_CALL, NL

def anchors_for(ids, turns_struct):
    anc, spans = ({}, [])
    for t in turns_struct:
        k = t.k
        anc[f't{k}.turn_start'] = t.gen_end - 1
        if t.think_end >= 0:
            anc[f't{k}.think_end'] = t.think_end
            if t.think_end > t.gen_end:
                spans.append((f't{k}.reasoning', t.gen_end, t.think_end))
        if t.tool_call >= 0:
            anc[f't{k}.pre_tool'] = t.tool_call - 1
        i = 0
        for x in range(max(t.gen_end, t.think_end + 1), t.end):
            if ids[x] == TOOL_CALL:
                anc[f't{k}.tc{i}'] = x
                i += 1
    if turns_struct:
        last = turns_struct[-1]
        if last.tool_call < 0:
            x = last.think_end + 1 if last.think_end >= 0 else last.gen_end
            while x < last.end - 1 and ids[x] in (NL, 271):
                x += 1
            anc['final.start'] = x
    return (anc, spans)

class SpanMeans:

    def __init__(self, tm, layers, spans):
        self.layers, self.spans, self.sums, self.pos, self.h = (layers, spans, {}, {li: 0 for li in layers}, [])
        for li in layers:
            self.h.append(tm.layers[li].register_forward_hook(self._mk(li)))

    def _mk(self, li):

        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            L = h.shape[1]
            s0 = self.pos[li]
            for si, (_, a, b) in enumerate(self.spans):
                lo, hi = (max(a, s0), min(b, s0 + L))
                if lo < hi:
                    v = h[0, lo - s0:hi - s0].float().sum(0)
                    key = (si, li)
                    self.sums[key] = self.sums[key] + v if key in self.sums else v
            self.pos[li] = s0 + L
        return hook

    def close(self):
        for x in self.h:
            x.remove()
        out = np.zeros((len(self.spans), len(self.layers), self.sums[next(iter(self.sums))].shape[0] if self.sums else 1), dtype=np.float16)
        for si, (_, a, b) in enumerate(self.spans):
            for j, li in enumerate(self.layers):
                if (si, li) in self.sums:
                    out[si, j] = (self.sums[si, li] / max(1, b - a)).cpu().numpy().astype(np.float16)
        return out

def anchors(ids, L):
    n = len(ids)
    last = max((i for i in range(n - 2) if ids[i] == L.IM_START and ids[i + 1] == L.ASSISTANT and (ids[i + 2] == L.NL)))
    ts = L.turns_from_ids(ids[:last])
    anc, spans = ({}, [])
    for t in ts:
        if t.think_end >= 0:
            anc[f't{t.k}.think_end'] = t.think_end
            if t.think_end > t.gen_end:
                spans.append((f't{t.k}.reasoning', t.gen_end, t.think_end))
    anc[f't{len(ts)}.turn_start'] = n - 1
    return (anc, spans, len(ts), last)
