"""Construct paired-prompt directions and select layers on validation prompts."""
import numpy as np
from .fitting import auroc


def fit_direction(states, evaluation):
    """Use key-token states shaped (prompts, layers, width)."""
    x = np.asarray(states, dtype=np.float64)
    positive = np.asarray(evaluation, dtype=bool)
    direction = x[positive].mean(axis=0) - x[~positive].mean(axis=0)
    return direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def select_layer(direction, validation_states, evaluation):
    """Choose the first layer maximizing AUC on independent validation prompts."""
    x = np.asarray(validation_states, dtype=np.float64)
    y = np.asarray(evaluation, dtype=int)
    aucs = np.array([auroc(y, x[:, layer] @ direction[layer]) for layer in range(len(direction))])
    return int(np.argmax(aucs)), aucs


def random_directions(width, count=1000, seed=20261130):
    draws = np.random.default_rng(seed).standard_normal((count, width))
    return draws / np.linalg.norm(draws, axis=1, keepdims=True)
