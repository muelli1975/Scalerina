"""Attach a verified package to the pinned release draft and check its digest."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def release_data(repository, tag):
    expression = f".[] | select(.tag_name == {json.dumps(tag)})"
    text = subprocess.check_output(
        ["gh", "api", f"repos/{repository}/releases", "--paginate", "--jq", expression], text=True,
    )
    return json.loads(text)


def upload_package(package, tag):
    repository = os.environ["GITHUB_REPOSITORY"]
    release = release_data(repository, tag)
    if not release["draft"] or release["target_commitish"] != os.environ["GITHUB_SHA"]:
        raise ValueError("The release draft targets a different revision")
    subprocess.run(["gh", "release", "upload", tag, str(package), "--clobber", "--repo", repository],
                   check=True)
    assets = {asset["name"]: asset for asset in release_data(repository, tag)["assets"]}
    expected = f"sha256:{digest(package)}"
    asset = assets[package.name]
    if asset["size"] != package.stat().st_size or asset["digest"] != expected:
        raise OSError(f"Release asset differs from verified package: {package.name}")
    print(f"Verified {package.name} {expected}", flush=True)


if __name__ == "__main__":
    upload_package(Path(sys.argv[2]), sys.argv[1])
