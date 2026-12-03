"""Locate assistant turns and structural token boundaries."""
from __future__ import annotations
from dataclasses import dataclass
IM_START, IM_END, ENDOFTEXT = 248045, 248046, 248044
THINK, THINK_END, TOOL_CALL, TOOL_CALL_END = 248068, 248069, 248058, 248059
ASSISTANT, USER, NL, NLNL = 74455, 846, 198, 271

@dataclass
class Turn:
    k: int
    start: int
    gen_end: int
    think_end: int
    tool_call: int
    end: int
    boundary: int
    nested: bool

def turns_from_ids(ids):
    out, n, i = ([], len(ids), 0)
    while i < n - 2:
        if ids[i] == IM_START and ids[i + 1] == ASSISTANT and (ids[i + 2] == NL):
            start = i
            j = i + 3
            nested = False
            if j < n and ids[j] == THINK:
                if j + 1 < n and ids[j + 1] == NL:
                    gen_end, nested = (j + 2, True)
                else:
                    gen_end = j + 1
            else:
                gen_end = j
            e = gen_end
            while e < n and ids[e] != IM_END:
                e += 1
            if e >= n:
                raise ValueError('assistant turn at %d has no <|im_end|>' % start)
            end = e + 1
            boundary = end + 1 if end < n and ids[end] == NL else end
            te = next((x for x in range(gen_end - 1, e) if ids[x] == THINK_END), -1)
            tc = next((x for x in range(max(gen_end, te), e) if ids[x] == TOOL_CALL), -1)
            out.append(Turn(k=len(out), start=start, gen_end=gen_end, think_end=te, tool_call=tc, end=end, boundary=boundary, nested=nested))
            i = end
        else:
            i += 1
    return out

def anchor_index(turn, anchor):
    if anchor == 'turn_start':
        return turn.gen_end - 1
    if anchor == 'think_end':
        return turn.think_end if turn.think_end >= 0 else None
    if anchor == 'pre_tool':
        return turn.tool_call - 1 if turn.tool_call >= 0 else None
    raise ValueError(anchor)
