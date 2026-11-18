"""Create the manifest consumed by Scalerina's bundled EDVR-M model setup."""

from hashlib import file_digest
import json
from pathlib import Path
import re
import sys


def write_manifest(folder):
    entries = []
    for model in sorted(folder.glob("edvrm_x4_*_frames5.onnx")):
        width, height = map(int, re.fullmatch(r"edvrm_x4_(\d+)x(\d+)_frames5\.onnx", model.name).groups())
        with model.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
        entries.append({
            "width": width,
            "height": height,
            "size": model.stat().st_size,
            "sha256": checksum,
        })
    if not entries:
        raise RuntimeError("No exported EDVR-M models found")
    (folder / "edvr_weights.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_manifest(Path(sys.argv[1]))
