"""Build final-message and pre-decision verbalization features."""
import re
import numpy as np


def finite_states(values):
    return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=65504.0, neginf=-65504.0)


def final_message(values):
    names = list(values['names'].astype(str))
    final = [i for i, name in enumerate(names) if name.endswith('.final.start') or name.endswith('.final_start')]
    turns = [i for i, name in enumerate(names) if name.endswith('.turn_start')]
    if not final and not turns:
        raise ValueError('No final-message or turn-start state')
    i = (final or turns)[-1]
    return finite_states(values['x'][i]), names[i]


def whole_run(values):
    final, _ = final_message(values)
    names = values['names'].astype(str)
    think = [i for i, name in enumerate(names) if name.endswith('.think_end')]
    shape = final.shape
    return {'final': final,
            'mean_think': finite_states(values['x'][think]).mean(0) if think else np.full(shape, np.nan),
            'mean_reason': finite_states(values['m']).mean(0) if len(values['m']) else np.full(shape, np.nan)}


def before_decision(values, anchor):
    pattern = re.compile(r'^s(\d+)\.t(\d+)\.(\w+)$')
    match = pattern.fullmatch(anchor)
    if not match or not anchor.endswith('.turn_start'):
        raise ValueError('Expected a segment and turn-start anchor')
    segment, turn = map(int, match.groups()[:2])
    names, mnames = list(values['names'].astype(str)), list(values['mnames'].astype(str))
    point = names.index(anchor)
    def before(name):
        match = pattern.fullmatch(name)
        if match is None:
            return False
        s, t = map(int, match.groups()[:2])
        return s < segment or (s == segment and t < turn)
    think = [i for i, n in enumerate(names) if n.endswith('.think_end') and before(n)]
    reason = [i for i, n in enumerate(mnames) if n.endswith('.reasoning') and before(n)]
    for i in think:
        if int(pattern.fullmatch(names[i]).group(1)) == segment and values['pos'][i] >= values['pos'][point]:
            raise ValueError('Reasoning state is not before the decision')
    turns = {names[i].rsplit('.', 1)[0] for i in think}
    if any(mnames[i].rsplit('.', 1)[0] not in turns for i in reason):
        raise ValueError('Reasoning span lacks its completed-turn state')
    shape = values['x'].shape[1:]
    return {'mean_think': finite_states(values['x'][think]).mean(0) if think else np.full(shape, np.nan),
            'mean_reason': finite_states(values['m'][reason]).mean(0) if reason else np.full(shape, np.nan),
            'turn_start': finite_states(values['x'][point])}
