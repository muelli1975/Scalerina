"""Verify the two packaged git archives, independently of tar/gzip timestamps."""
import gzip
import hashlib
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

SOURCES = "Scalerina/licenses/FFmpeg-x264-sources.tar.gz"
REVISIONS = {
    "ffmpeg-source.tar": "74e4393595cf2b5857f0da925c4e0dd74ea306e5",
    "x264-source.tar": "c24e06c2e184345ceb33eb20a15d1024d9fd3497",
}


def check(value, expected):
    if value != expected:
        raise ValueError((value, expected))


def packaged(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            return archive.read(SOURCES)
    with tarfile.open(path, "r:gz") as archive:
        return archive.extractfile(SOURCES).read()


def inspect(data, manifest):
    record, = (r for r in manifest["files"] if r["path"] == SOURCES)
    check(len(data), record["size"])
    check(hashlib.sha256(data).hexdigest(), record["sha256"])
    print(SOURCES, record["sha256"])
    results = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
        check(sorted(bundle.getnames()), sorted(REVISIONS))
        for member in bundle:
            check(member.isfile(), True)
            with bundle.extractfile(member) as stream:
                content = stream.read()
            with tarfile.open(fileobj=io.BytesIO(content), mode="r:") as repo:
                revision = repo.pax_headers.get("comment")
                check(revision, REVISIONS[member.name])
                paths = repo.getnames()
                if not paths or not all(p.startswith(member.name.split("-")[0]+"/") or
                                        p == member.name.split("-")[0] for p in paths):
                    raise ValueError(member.name)
            results[member.name] = (len(paths), len(content), hashlib.sha256(content).hexdigest())
            print(member.name, revision, results[member.name], "outer mtime", member.mtime)
    return results


def main(inventory, candidate):
    with gzip.open(inventory) as stream:
        report = json.load(stream)
    check(report["spec"]["app"], "Scalerina")
    previous, = report["previous"]["archives"]
    path = Path(".inventory") / previous["name"]
    with path.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest(), previous["sha256"])
    old = inspect(packaged(path), report["previous"])
    new = inspect(Path(candidate).read_bytes(), report["candidate"])
    check(new, old)
    # A modified nested archive must fail even if the package version stays the same.
    changed = dict(new)
    changed["x264-source.tar"] = (0, 0, "invalid")
    try:
        check(changed, old)
    except ValueError:
        print("PASS: matched both git archives, rejected changed source digest")
    else:
        raise RuntimeError("Comparison did not detect a changed digest")


if __name__ == "__main__":
    main(*sys.argv[1:])
