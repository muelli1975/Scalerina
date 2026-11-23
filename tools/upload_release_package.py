"""Attach a verified package to the pinned release draft and check its digest."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

GITHUB_LIMIT = 2 * 1024**3
PART_SIZE = 1900 * 1024**2


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def split_package(package):
    with package.open("rb") as source:
        number = 0
        remaining = package.stat().st_size
        while remaining:
            number += 1
            part = package.with_name(f"{package.name}.{number:03d}")
            count = min(remaining, PART_SIZE)
            with part.open("wb") as output:
                while count:
                    block = source.read(min(count, 8 * 1024**2))
                    if not block:
                        raise OSError(f"Could not read {package}")
                    output.write(block)
                    count -= len(block)
                    remaining -= len(block)
            yield part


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
    files = [package]
    if package.stat().st_size >= GITHUB_LIMIT:
        files = list(split_package(package))
        with package.open("rb") as original:
            for part in files:
                with part.open("rb") as file:
                    for block in iter(lambda: file.read(8 * 1024**2), b""):
                        if block != original.read(len(block)):
                            raise OSError(f"Split package differs from the verified input: {part}")
            if original.read(1):
                raise OSError("Split package is incomplete")
        print(f"Complete ZIP SHA-256: {digest(package)}", flush=True)
    subprocess.run(["gh", "release", "upload", tag, *map(str, files), "--clobber", "--repo", repository],
                   check=True)
    assets = {asset["name"]: asset for asset in release_data(repository, tag)["assets"]}
    for path in files:
        expected = f"sha256:{digest(path)}"
        asset = assets[path.name]
        if asset["size"] != path.stat().st_size or asset["digest"] != expected:
            raise OSError(f"Release asset differs from verified package: {path.name}")
        print(f"Verified {path.name} {expected}", flush=True)


if __name__ == "__main__":
    upload_package(Path(sys.argv[2]), sys.argv[1])
