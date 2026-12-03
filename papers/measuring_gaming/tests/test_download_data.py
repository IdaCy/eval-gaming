import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def downloader():
    path = Path(__file__).resolve().parents[3] / "download_data.py"
    spec = importlib.util.spec_from_file_location("paper_downloader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_existing_download_selection_is_unchanged(downloader, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(downloader, "snapshot_download", lambda **kwargs: calls.append(kwargs))
    assert downloader.download(tmp_path, "revision", False) == tmp_path
    assert calls == [dict(repo_id=downloader.DATASET, repo_type="dataset", revision="revision", local_dir=tmp_path,
                          token=False, allow_patterns=[f"{name}/**" for name in downloader.SMALL_DIRECTORIES]
                          + ["LICENSE", "LICENSES.md", "README.md", "licenses/**"])]
    assert all((tmp_path / name).is_dir() for name in downloader.BULK_DIRECTORIES)


def test_paper_download_uses_configured_repository_and_exact_manifest(downloader, monkeypatch, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"hf_runs": "example/results", "paper_slug": "measuring_gaming"}))
    contents = b"value\n3\n"
    table = {"path": "measuring_gaming/tables/result.csv", "bytes": len(contents),
             "sha256": hashlib.sha256(contents).hexdigest(), "bulk": False}
    bulk = dict(table, path="measuring_gaming/runs/part.parquet", bulk=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"repo_key": "hf_runs", "files": [table, bulk]}))
    calls = []
    def fetch(**kwargs):
        calls.append(kwargs)
        for name in kwargs["allow_patterns"]:
            path = kwargs["local_dir"] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
    monkeypatch.setattr(downloader, "snapshot_download", fetch)
    destination = tmp_path / "data"
    downloader.download_measuring_gaming(destination, "snapshot", config_path=config, manifest_path=manifest)
    assert calls[0]["repo_id"] == "example/results"
    assert calls[0]["allow_patterns"] == [table["path"]]
    assert calls[0]["revision"] == "snapshot"
    assert not (destination / bulk["path"]).exists()
    table["sha256"] = "0" * 64
    manifest.write_text(json.dumps({"repo_key": "hf_runs", "files": [table]}))
    with pytest.raises(ValueError, match="checksum"):
        downloader.download_measuring_gaming(destination, config_path=config, manifest_path=manifest)


def test_manifest_rejects_paths_outside_paper(downloader, monkeypatch, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"hf_runs": "example/results", "paper_slug": "measuring_gaming"}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"repo_key": "hf_runs", "files": [{"path": "../outside"}]}))
    monkeypatch.setattr(downloader, "snapshot_download", lambda **kwargs: pytest.fail("Unexpected download"))
    with pytest.raises(ValueError, match="manifest path"):
        downloader.download_measuring_gaming(tmp_path, config_path=config, manifest_path=manifest)
