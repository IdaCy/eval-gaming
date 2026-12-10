import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from httpx2 import Request, Response
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RevisionNotFoundError


@pytest.fixture
def downloader():
    path = Path(__file__).resolve().parents[3] / "download_data.py"
    spec = importlib.util.spec_from_file_location("paper_downloader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def one_file_manifest(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"hf_runs": "example/results", "paper_slug": "measuring_gaming"}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"repo_key": "hf_runs", "files": [
        {"path": "measuring_gaming/tables/result.csv", "bytes": 1, "sha256": "0" * 64, "bulk": False}]}))
    return {"config_path": config, "manifest_path": manifest}


@pytest.mark.parametrize("kind, status, advice", [
    (GatedRepoError, 403, "accept the dataset terms at https://huggingface.co/datasets/"),
    (HfHubHTTPError, 401, "hf auth login"),
    (RevisionNotFoundError, 404, "has no revision 'v9'"),
])
def test_access_and_revision_errors_end_with_one_line_of_advice(downloader, monkeypatch, tmp_path, kind, status, advice):
    def fetch(**kwargs):
        request = Request("GET", "https://huggingface.co/api/datasets/" + kwargs["repo_id"])
        raise kind(f"{status} Client Error", response=Response(status, request=request))
    monkeypatch.setattr(downloader, "snapshot_download", fetch)
    monkeypatch.setattr(sys, "argv", ["download_data.py", "--data", str(tmp_path / "data"), "--revision", "v9"])
    with pytest.raises(SystemExit) as stop:
        downloader.main()
    assert stop.value.code.startswith("error: ") and advice in stop.value.code and "\n" not in stop.value.code


def test_file_missing_after_download_explains_access(downloader, monkeypatch, tmp_path):
    monkeypatch.setattr(downloader, "snapshot_download", lambda **kwargs: None)
    with pytest.raises(downloader.DownloadError, match="was not downloaded; if you have not yet, accept"):
        downloader.download_measuring_gaming(tmp_path / "data", **one_file_manifest(tmp_path))


def test_manifest_includes_the_table_schema():
    manifest = json.loads((Path(__file__).resolve().parents[1] / "download_manifest.json").read_text())
    schema = [record for record in manifest["files"] if record["path"] == "measuring_gaming/SCHEMA.json"]
    assert len(schema) == 1 and not schema[0]["bulk"]
