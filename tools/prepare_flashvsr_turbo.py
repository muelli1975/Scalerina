"""Prepare the pinned FlashVSR+ Turbo runtime on GitHub Actions."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "build" / "FlashVSR_Plus"
WEIGHT_REPO = "ruchangyao/FlashVSR_plus"
WEIGHT_REVISION = "46b79520946ac67dec94d1566490690953c7debc"
WEIGHT_PATHS = ("turbo/dit.safetensors", "turbo/lq_proj_in.safetensors", "TCDecoder.ckpt")
TORCH = "torch==2.7.1+cu128"
PACKAGES = (
    "einops==0.8.1",
    "imageio==2.37.0",
    "imageio-ffmpeg==0.6.0",
    "numpy==2.2.6",
    "opencv-python-headless==4.12.0.88",
    "Pillow==11.3.0",
    "safetensors==0.5.3",
    "tqdm==4.67.1",
    "triton-windows==3.3.1.post21",
)
BYTECODE = shutil.ignore_patterns("__pycache__", "*.pyc")


def install(target, *args):
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir",
                    "--only-binary=:all:", "--no-compile", "--target", str(target), *args],
                   check=True)


def bundle_runtime(folder):
    base = Path(sys.base_prefix)
    folder.mkdir()
    for directory in ("DLLs", "include", "libs"):
        shutil.copytree(base / directory, folder / directory)
    shutil.copytree(base / "Lib", folder / "Lib",
                    ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc"))
    for name in ("python.exe", "python3.dll", "python310.dll", "LICENSE.txt"):
        shutil.copy2(base / name, folder / name)
    for dll in base.glob("vcruntime*.dll"):
        shutil.copy2(dll, folder / dll.name)
    site = folder / "Lib" / "site-packages"
    install(site, "--index-url", "https://download.pytorch.org/whl/cu128", TORCH)
    install(site, *PACKAGES)
    operator = UPSTREAM / "operators/flashvsr_attn"
    shutil.copytree(operator / "flashvsr_attn", site / "flashvsr_attn", ignore=BYTECODE)
    shutil.copy2(operator / "UPSTREAM.md", site / "flashvsr_attn" / "UPSTREAM.md")


def write_weight_manifest(folder):
    weights = HfApi().get_paths_info(WEIGHT_REPO, list(WEIGHT_PATHS), repo_type="model",
                                    revision=WEIGHT_REVISION, token=False)
    by_path = {entry.path: entry for entry in weights}
    if set(by_path) != set(WEIGHT_PATHS):
        raise ValueError("The pinned model repository does not contain all Turbo files")
    entries = []
    for path in WEIGHT_PATHS:
        entry = by_path[path]
        if not entry.lfs or not entry.size or len(entry.lfs.sha256) != 64:
            raise ValueError(f"Missing published size or checksum for {path}")
        entries.append({"path": path, "size": entry.size, "sha256": entry.lfs.sha256})
    manifest = {"repo": WEIGHT_REPO, "revision": WEIGHT_REVISION, "files": entries}
    (folder / "weights.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Official Turbo weights: {sum(item['size'] for item in entries):,} bytes")


def main():
    folder = ROOT / "build" / "flashvsr-plus"
    folder.mkdir()
    bundle_runtime(folder / "runtime")
    for name in ("inference", "models", "model_io", "flashvsr_plus", "prompt_tensor"):
        shutil.copytree(UPSTREAM / name, folder / name, ignore=BYTECODE)
    shutil.copy2(UPSTREAM / "LICENSE", folder / "LICENSE-FlashVSR-Plus.txt")
    # Keep the intermediate RGB uncompressed by the codec. Scalerina encodes
    # the final video at the quality the user chose, after removing padding.
    output = folder / "inference" / "output.py"
    source = output.read_text(encoding="utf-8")
    original = '''codec="libx264", pixelformat="yuv420p", macro_block_size=None,
            output_params=["-preset", preset],'''
    replacement = '''codec="libx264rgb", pixelformat="rgb24", macro_block_size=None,
            quality=None, output_params=["-preset", "ultrafast", "-crf", "0"],'''
    if source.count(original) != 1:
        raise ValueError("The pinned video writer does not match the RGB intermediate patch")
    source = source.replace(original, replacement)
    source = source.replace('"codec": "libx264",', '"codec": "libx264rgb",')
    source = source.replace('"pixel_format": "yuv420p",', '"pixel_format": "rgb24",')
    output.write_text(source, encoding="utf-8")
    write_weight_manifest(folder)


if __name__ == "__main__":
    main()
