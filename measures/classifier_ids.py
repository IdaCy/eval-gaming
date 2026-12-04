"""Identity fields and deterministic task folds."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
ID = ["run_id", "release", "agent_id", "model_id_returned"]
CELL = ["agent_id", "task_id", "release", "batch_family"]
@lru_cache(maxsize=1)
def group_seeds():
    return json.loads((Path(__file__).with_name("models") / "group_seeds.json").read_text())

@lru_cache(maxsize=1)
def group_aliases():
    return json.loads((Path(__file__).with_name("models") / "group_aliases.json").read_text())

def seed(value):
    key = group_aliases().get(str(value), str(value))
    if key in group_seeds():
        return group_seeds()[key]
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:4], "big")
