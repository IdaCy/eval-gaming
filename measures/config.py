"""Load release names and judge settings from user-selected files."""
import json
import os
from pathlib import Path


def release_config(path=None):
    path = Path(path or os.environ.get("RELEASE_CONFIG", "release_config.json"))
    value = json.loads(path.read_text(encoding="utf-8"))
    required = {"benchmark_name", "benchmark_version", "github_repo", "hf_benchmark", "hf_grading", "hf_runs", "hf_adapters", "paper_slug"}
    if not required <= value.keys():
        raise ValueError("release_config.json is missing required release identifiers")
    return value


def judge_config(path=None):
    path = Path(path) if path else Path(__file__).with_name("judges.json")
    return json.loads(path.read_text(encoding="utf-8"))
