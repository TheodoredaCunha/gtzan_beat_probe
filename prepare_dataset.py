"""Download the MARBLE-associated official per-task JSONL manifests (and optionally audio)."""
import argparse
import json
import shutil
from pathlib import Path

import yaml

from src.splits import MANIFEST_NAMES, read_manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "config.yaml")
    parser.add_argument("--audio", action="store_true", help="Also download GTZAN audio: about 1.3 GB")
    args = parser.parse_args()
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    base = args.config.resolve().parent
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))["dataset"]
    revision = HfApi().dataset_info(settings["manifest_repo"], revision=settings["manifest_revision"]).sha
    repo = settings["manifest_repo"]
    dest = (base / settings["manifest_dir"]).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for filename in MANIFEST_NAMES.values():
        local = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
        target = dest / filename
        if target.exists() and target.read_bytes() != Path(local).read_bytes():
            raise FileExistsError(f"Existing manifest differs: {target}. Back it up before replacing.")
        if not target.exists():
            shutil.copyfile(local, target)
    manifests = read_manifests(dest)
    (dest / "source.json").write_text(json.dumps({"repo": repo, "revision": revision}, indent=2))
    print("Published manifest sizes:", {k: len(v) for k, v in manifests.items()})
    if args.audio:
        snapshot_download(repo, repo_type="dataset", revision=revision,
                          allow_patterns=["genres/*/*.wav", "genres/*/*.au", "genres/*/*.flac"],
                          local_dir=str((base / settings["root"]).resolve()))
    print(f"Manifests ready: {dest}")


if __name__ == "__main__":
    main()
