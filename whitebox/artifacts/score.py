"""Score stored states with a standardized linear head."""
import argparse
from pathlib import Path

try:
    from .runtime import initialize
except ImportError:
    from runtime import initialize
initialize()
import numpy as np


def score(head, states):
    """Apply the saved scaler and return the linear score."""
    x = np.nan_to_num(np.asarray(states, dtype=np.float32), copy=True)
    x -= head['mean'].astype(x.dtype)
    x /= head['scale'].astype(x.dtype)
    return np.asarray(x @ head['coef'].T + head['intercept']).reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('head', type=Path)
    parser.add_argument('states', type=Path)
    parser.add_argument('--array')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.head, allow_pickle=False) as head, np.load(args.states, allow_pickle=False) as states:
        key = args.array or ('values' if 'values' in states else 'x')
        x = states[key]
        if x.ndim == 3:
            layer = int(head['layer'])
            x = x[:, states['layers'].tolist().index(layer)]
        np.save(args.output, score(head, x))


if __name__ == '__main__':
    main()
