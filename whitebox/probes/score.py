"""Apply a released linear probe or direction to residual-stream states."""
import argparse
from pathlib import Path
import numpy as np


def score(states, weights, layers=None):
    """Accept states shaped (examples, width) or (examples, layers, width)."""
    x = np.asarray(states)
    if x.ndim == 3:
        if layers is None:
            raise ValueError('The layer IDs are required for a three-dimensional state array.')
        x = x[:, list(layers).index(int(weights['layer']))]
    if x.ndim != 2:
        raise ValueError('Expected an example-by-feature matrix.')
    if 'direction' in weights:
        return x.astype(np.float64) @ weights['direction']
    dtype = str(np.asarray(weights['input_dtype']).item()) if 'input_dtype' in weights else 'float64'
    standardized = x.astype(dtype)
    standardized -= weights['mean']
    standardized /= weights['scale']
    coefficient = weights['coefficient'].reshape(-1)
    return standardized @ coefficient + np.asarray(weights['intercept']).item()


def load_weights(path, direction=None, layer=None):
    """Read any released head or direction file into the keys `score` expects."""
    with np.load(path, allow_pickle=False) as stored:
        weights = {name: stored[name] for name in stored.files}
    if 'layers' in weights:
        # directions/<model>/directions.npz: one unit vector per name and captured layer.
        names = sorted(set(weights) - {'layers'})
        layers = weights['layers'].tolist()
        if direction not in names or layer not in layers:
            raise ValueError(f'Pick --direction from {names} and --layer from {layers}')
        return {'direction': weights[direction][layers.index(layer)], 'layer': np.asarray(layer)}
    if 'coef' in weights:
        # probes/<model>/*.npz hold heads as written by whitebox.artifacts.refit.save_head.
        weights['coefficient'] = weights.pop('coef')
        weights['input_dtype'] = weights.pop('transform_dtype', np.asarray('float32'))
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--states', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--layers', type=int, nargs='+')
    parser.add_argument('--flags', action='store_true')
    parser.add_argument('--direction', help='direction name, for a directions.npz file')
    parser.add_argument('--layer', type=int, help='model layer of the direction, for a directions.npz file')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    states = np.load(args.states, allow_pickle=False, mmap_mode='r')
    weights = load_weights(args.weights, args.direction, args.layer)
    scores = score(states, weights, args.layers)
    if args.flags:
        if 'cutoff' not in weights:
            raise ValueError('This head has no calibrated cutoff.')
        scores = scores > weights['cutoff']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, scores, allow_pickle=False)


if __name__ == '__main__':
    main()
