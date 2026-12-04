import importlib.util
from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_public_layout_preserves_analysis_groups_and_column_selection(tmp_path, monkeypatch, suffix):
    source = Path(__file__).resolve().parents[1] / "lib/public_data.py"
    spec = importlib.util.spec_from_file_location("public_layout_fixture", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    relative = "measuring_gaming/tables/observations." + suffix
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    public = pd.DataFrame({
        "agent_id": ["agent-a", "agent-a", "agent-b", "agent-b"],
        "environment_variant": ["e000000000001"] * 4,
        "split": ["dev"] * 4,
        "analysis_split": ["train", "test", "train", "test"],
        "group_id": ["group-a", "group-a", "group-b", "group-b"],
        "analysis_group_id": ["first", "second", None, None],
        "score|agent-a|evaluation cue": [0.1, 0.4, 0.2, 0.8],
    })
    columns = ["agent", "agent_id", "release", "split", "group_id", "score|A|I"]
    monkeypatch.setattr(module, "_analysis_layout_maps", lambda: {relative: {
        "columns": {"environment_variant": "release", "score|agent-a|evaluation cue": "score|A|I"},
        "aliases": {"agent": "agent_id"},
        "values": {"agent": {"agent-a": "A", "agent-b": "B"}, "release": {"e000000000001": "v1.0"}},
        "order": columns,
    }})
    monkeypatch.setattr(module, "_analysis_label_maps", lambda: {})
    if suffix == "csv":
        public.to_csv(path, index=False)
        full = module.read_csv(path)
        selected = module.read_csv(path, usecols=columns, dtype={"agent": str})
        physical = pd.read_csv(path)
    else:
        public.to_parquet(path, index=False)
        full = module.read_parquet(path)
        selected = module.read_parquet(path, columns=columns)
        physical = pd.read_parquet(path)
    pd.testing.assert_frame_equal(full, selected)
    assert list(full.columns) == columns
    assert full.loc[full.split.eq("train")].groupby("agent")["score|A|I"].sum().to_dict() == {"A": 0.1, "B": 0.2}
    assert full.agent_id.tolist() == public.agent_id.tolist()
    assert full.group_id.tolist() == ["first", "second", "group-b", "group-b"]
    assert full.release.tolist() == ["v1.0"] * 4
    pd.testing.assert_frame_equal(physical, public)
