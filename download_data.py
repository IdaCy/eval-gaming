"""Download the public inputs for the paper analyses."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DATASET = "idacy/eval-gaming"
SMALL_DIRECTORIES = ("tables", "tasks", "setups", "prompts", "samples")
BULK_DIRECTORIES = ("runs", "labels")


def download(destination, revision="main", include_bulk=False):
    destination = Path(destination)
    directories = SMALL_DIRECTORIES + (BULK_DIRECTORIES if include_bulk else ())
    snapshot_download(
        repo_id=DATASET,
        repo_type="dataset",
        revision=revision,
        local_dir=destination,
        token=False,
        allow_patterns=[f"{name}/**" for name in directories] + ["LICENSE", "LICENSES.md", "README.md", "licenses/**"],
    )
    for name in BULK_DIRECTORIES:
        (destination / name).mkdir(parents=True, exist_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--include-bulk", action="store_true", help="Also download runs/ and labels/ when available.")
    parser.add_argument("--paper", choices=("measuring_gaming",))
    args = parser.parse_args()
    if args.paper == "measuring_gaming":
        print(download_measuring_gaming(args.data, args.revision, args.include_bulk))
    else:
        print(download(args.data, args.revision, args.include_bulk))


def download_measuring_gaming(destination, revision="main", include_bulk=False, *, config_path=None, manifest_path=None):
    """Download and verify the files declared for this paper."""
    import hashlib
    import json

    root = Path(__file__).resolve().parent
    config = json.loads(Path(config_path or root / "release_config.json").read_text())
    manifest = json.loads(Path(manifest_path or root / "papers/measuring_gaming/download_manifest.json").read_text())
    selected = [record for record in manifest["files"] if include_bulk or not record.get("bulk", False)]
    destination = Path(destination)
    for record in selected:
        path = Path(record["path"])
        if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != config["paper_slug"]:
            raise ValueError("Invalid paper manifest path")
    snapshot_download(repo_id=config[manifest["repo_key"]], repo_type="dataset", revision=revision,
                      local_dir=destination, allow_patterns=[record["path"] for record in selected])
    for record in selected:
        path = destination / record["path"]
        if path.stat().st_size != record["bytes"]:
            raise ValueError("Downloaded size differs: " + record["path"])
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError("Downloaded checksum differs: " + record["path"])
    return destination


if __name__ == "__main__":
    main()
