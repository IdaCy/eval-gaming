"""Deterministic serialization and local atomic writes."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    if not isinstance(value, (bytes, str)):
        value = canonical(value)
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        f.write(canonical(value) + "\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prompt_text(name):
    return (Path(__file__).with_name("prompts") / name).read_text(encoding="utf-8")


def strip_view_header(text):
    lines = text.splitlines(keepends=True)
    if lines and lines[0].startswith("# VIEW: "):
        lines.pop(0)
        if lines and lines[0].startswith("# header: "):
            lines.pop(0)
    return "".join(lines)
