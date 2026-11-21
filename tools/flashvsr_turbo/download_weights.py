"""Explicitly download and verify the three pinned FlashVSR+ Turbo weights."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent


def verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == entry["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify model files without network access.")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "weights.json").read_text(encoding="utf-8"))
    checkpoint_dir = ROOT / "ckpts"
    for entry in manifest["files"]:
        relative_path = entry["path"]
        path = checkpoint_dir / relative_path
        if not verified(path, entry):
            if args.check:
                parser.exit(1, f"Missing or invalid: {relative_path}\n")
            if shutil.disk_usage(ROOT).free < entry["size"]:
                parser.exit(1, f"Not enough disk space for {relative_path}\n")
            print(f"Downloading {relative_path} ({entry['size'] / 1e9:.2f} GB)", flush=True)
            hf_hub_download(manifest["repo"], relative_path, revision=manifest["revision"],
                            repo_type="model", local_dir=checkpoint_dir, token=False,
                            force_download=path.exists())
            if not verified(path, entry):
                parser.exit(1, f"SHA-256 verification failed: {relative_path}\n")
        print(f"Verified {relative_path}", flush=True)


if __name__ == "__main__":
    main()
