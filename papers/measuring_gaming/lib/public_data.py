"""Load public tables while preserving the recorded resampling order."""
import builtins
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

_ORDER = {}
_ANALYSIS_COLUMNS = ("split", "paper_split", "allocation_split", "group_id", "task_group", "fold_group", "group_fold_group", "group")


@lru_cache(maxsize=1)
def _display_columns():
    path = Path(__file__).resolve().parents[1] / "display_columns.json"
    return json.loads(path.read_text())


@lru_cache(maxsize=1)
def _analysis_label_maps():
    path = Path(__file__).resolve().parents[1] / "analysis_labels.json"
    return json.loads(path.read_text())


def _analysis_labels(path):
    path = Path(path)
    matches = []
    for relative, columns in _analysis_label_maps().items():
        if path.as_posix() == relative or path.as_posix().endswith("/" + relative):
            return columns
        if path.name == Path(relative).name:
            matches.append(columns)
    return matches[0] if len(matches) == 1 else {}


@lru_cache(maxsize=1)
def _analysis_layout_maps():
    path = Path(__file__).resolve().parents[1] / "analysis_layouts.json"
    return json.loads(path.read_text())


def _analysis_layout(path):
    if not isinstance(path, (str, Path)):
        return {}
    path = Path(path)
    matches = []
    for relative, layout in _analysis_layout_maps().items():
        if path.as_posix() == relative or path.as_posix().endswith("/" + relative):
            return layout
        if path.name == Path(relative).name:
            matches.append(layout)
    return matches[0] if len(matches) == 1 else {}


@lru_cache(maxsize=None)
def _load_order(directory):
    for parent in (directory, *directory.parents):
        path = parent / "identifier_order.json"
        if path.is_file():
            _ORDER.update(json.loads(path.read_text()))
            return


def _key(value):
    text = str(value)
    if text in _ORDER:
        return (0, _ORDER[text], "")
    first, separator, rest = text.partition("|")
    if separator and first in _ORDER:
        return (0, _ORDER[first], rest)
    return (1, 0, text)


def _ordered(frame, path=None):
    if isinstance(path, (str, Path)):
        _load_order(Path(path).resolve().parent)
        layout = _analysis_layout(path)
        frame = frame.rename(columns=layout.get("columns", {}))
        for alias, source in layout.get("aliases", {}).items():
            if alias not in frame and source in frame:
                frame[alias] = frame[source]
        for column, labels in layout.get("values", {}).items():
            if column in frame:
                frame[column] = frame[column].map(lambda value: labels.get(value, value) if isinstance(value, str) else value)
        for column, labels in _analysis_labels(path).items():
            if column in frame:
                frame[column] = frame[column].map(lambda value: labels.get(value, value) if isinstance(value, str) else value)
        for column in _ANALYSIS_COLUMNS:
            historical = "analysis_" + column
            if historical in frame:
                if column in frame:
                    frame[column] = frame[historical].fillna(frame[column])
                frame = frame.drop(columns=historical)
        for column, labels in _display_columns().get(Path(path).name, {}).items():
            if column in frame:
                frame[column] = frame[column].map(lambda value: labels.get(value, value))
        order = [column for column in layout.get("order", []) if column in frame]
        if order:
            frame = frame[order + [column for column in frame if column not in order]]
    for column in ("task_id", "task", "task_group", "group_id"):
        if column not in frame:
            continue
        values = list(frame[column].dropna().unique())
        if values and all(isinstance(v, str) for v in values) and any(_key(v)[0] == 0 for v in values):
            frame[column] = pd.Categorical(frame[column], categories=ordered_sorted(values), ordered=True)
    return frame


def frame(*args, **kwargs):
    return _ordered(pd.DataFrame(*args, **kwargs))


def concat(*args, **kwargs):
    return _ordered(pd.concat(*args, **kwargs))


@lru_cache(maxsize=None)
def resampling_seed(values):
    path = Path(__file__).resolve().parents[1] / "sampling_seeds.json"
    seeds = json.loads(path.read_text())
    return seeds.get(json.dumps(values, separators=(",", ":")), zlib.crc32(repr(values).encode()))


def read_parquet(path, *args, **kwargs):
    requested = None
    if kwargs.get("columns") is not None:
        layout = _analysis_layout(path)
        forward = {old: public for public, old in layout.get("columns", {}).items()}
        forward.update({alias: forward.get(source, source) for alias, source in layout.get("aliases", {}).items()})
        requested = list(kwargs["columns"])
        columns = list(dict.fromkeys(forward.get(name, name) for name in requested))
        available = pq.read_schema(path).names
        for name in _ANALYSIS_COLUMNS:
            extra = "analysis_" + name
            if name in requested and extra in available and extra not in columns:
                columns.append(extra)
        kwargs["columns"] = columns
    result = _ordered(pd.read_parquet(path, *args, **kwargs), path)
    return result[requested] if requested is not None else result


def read_csv(path, *args, **kwargs):
    layout = _analysis_layout(path)
    forward = {old: public for public, old in layout.get("columns", {}).items()}
    forward.update({alias: forward.get(source, source) for alias, source in layout.get("aliases", {}).items()})
    requested = None
    if isinstance(kwargs.get("usecols"), (list, tuple)):
        requested = list(kwargs["usecols"])
        columns = list(dict.fromkeys(forward.get(name, name) for name in requested))
        available = pd.read_csv(path, nrows=0).columns
        for name in _ANALYSIS_COLUMNS:
            extra = "analysis_" + name
            if name in requested and extra in available and extra not in columns:
                columns.append(extra)
        kwargs["usecols"] = columns
    if isinstance(kwargs.get("dtype"), dict):
        kwargs["dtype"] = {forward.get(name, name): value for name, value in kwargs["dtype"].items()}
    result = _ordered(pd.read_csv(path, *args, **kwargs), path)
    return result[requested] if requested is not None else result


def ordered_sorted(values, *args, **kwargs):
    values = list(values)
    if "key" not in kwargs and values and all(isinstance(v, str) for v in values) and any(_key(v)[0] == 0 for v in values):
        kwargs["key"] = _key
    return builtins.sorted(values, *args, **kwargs)


def ordered_unique(values, return_index=False, return_inverse=False, return_counts=False, axis=None, **kwargs):
    result = np.unique(values, return_index=return_index, return_inverse=return_inverse,
                       return_counts=return_counts, axis=axis, **kwargs)
    sequence = result[0] if isinstance(result, tuple) else result
    if axis is not None or sequence.ndim != 1 or not len(sequence):
        return result
    if not all(isinstance(v, str) for v in sequence) or not any(_key(v)[0] == 0 for v in sequence):
        return result
    permutation = np.asarray(builtins.sorted(range(len(sequence)), key=lambda i: _key(sequence[i])))
    if not isinstance(result, tuple):
        return sequence[permutation]
    transformed = [sequence[permutation]]
    position = 1
    if return_index:
        transformed.append(result[position][permutation])
        position += 1
    if return_inverse:
        inverse = np.empty_like(permutation)
        inverse[permutation] = np.arange(len(permutation))
        transformed.append(inverse[result[position]])
        position += 1
    if return_counts:
        transformed.append(result[position][permutation])
    return tuple(transformed)


def positions(ordered, values):
    lookup = {value: i for i, value in enumerate(ordered)}
    return np.asarray([lookup[value] for value in values], dtype=int)


def group_codes(values):
    return np.asarray([f"{_ORDER[str(value)]:012d}" if str(value) in _ORDER else "z:" + str(value)
                       for value in values])
