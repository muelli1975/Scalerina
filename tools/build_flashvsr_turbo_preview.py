"""Build the FlashVSR+ Turbo comparison package on GitHub Actions."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "build" / "FlashVSR_Plus"
PREVIEW = ROOT / "tools" / "flashvsr_turbo"
NAME = "Scalerina_FlashVSR_Plus_Turbo_Windows_Test"
WEIGHT_REPO = "ruchangyao/FlashVSR_plus"
WEIGHT_REVISION = "46b79520946ac67dec94d1566490690953c7debc"
WEIGHT_PATHS = ("turbo/dit.safetensors", "turbo/lq_proj_in.safetensors", "TCDecoder.ckpt")
TORCH = "torch==2.7.1+cu128"
PACKAGES = (
    "einops==0.8.1",
    "huggingface-hub==0.36.0",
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


def make_sample(folder, python):
    ffmpeg = subprocess.check_output([str(python), "-I", "-c",
                                     "from imageio_ffmpeg import get_ffmpeg_exe; print(get_ffmpeg_exe())"],
                                    cwd=folder, text=True).strip()
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc2=size=768x512:rate=24:duration=2",
                    "-vf", "scale=192:128", "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p",
                    str(folder / "testclip.mp4")], check=True)


def verify_preview(folder):
    python = folder / "runtime" / "python.exe"
    # Run the shipped entry point from a directory containing spaces.
    result = subprocess.check_output([str(python), "-E", "-s", "-X", "utf8",
                                      "-m", "inference.run_stream", "--help"],
                                     cwd=folder, text=True, encoding="utf-8")
    for flag in ("--mode", "triton_block_sparse", "--decode-every", "--max-frames"):
        if flag not in result:
            raise ValueError(f"FlashVSR+ CLI is missing {flag}")
    subprocess.run([str(python), "-E", "-s", "-X", "utf8", "-c", """
from pathlib import Path
import cv2
import torch
import triton
from flashvsr_attn import stream_block_sparse_attention
from inference.presets import model_paths_for_mode, stream_config_for_mode

assert torch.__version__ == "2.7.1+cu128", torch.__version__
assert torch.version.cuda == "12.8", torch.version.cuda
assert callable(stream_block_sparse_attention)
preset = stream_config_for_mode("turbo", hardware_profile="generic")
assert preset.is_hybrid_sliding and preset.dtype == "bf16"
assert preset.decoder.kind == "tiny"
paths = model_paths_for_mode(Path.cwd(), "turbo")
assert paths.dit.endswith("dit.safetensors") and Path(paths.context).is_file()
for guide in ("README_DE.md", "README_EN.md"):
    assert Path(guide).is_file()
clip = cv2.VideoCapture("testclip.mp4")
try:
    assert clip.isOpened()
    assert (int(clip.get(3)), int(clip.get(4)), int(clip.get(7))) == (192, 128, 48)
finally:
    clip.release()
print(f"Windows package checked: CUDA Torch {torch.__version__}, Triton {triton.__version__}, Turbo and 48-frame clip")
"""], cwd=folder, check=True)
    subprocess.run([str(python), "-I", "download_weights.py", "--help"], cwd=folder, check=True)


def main():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 10):
        raise RuntimeError("Build on Windows with CPython 3.10")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="flashvsr-stage-", dir=ROOT / "build") as temporary:
        stage = Path(temporary)
        folder = stage / "FlashVSR Plus Turbo"
        folder.mkdir()
        bundle_runtime(folder / "runtime")
        for name in ("inference", "models", "model_io", "flashvsr_plus", "prompt_tensor"):
            shutil.copytree(UPSTREAM / name, folder / name, ignore=BYTECODE)
        shutil.copy2(UPSTREAM / "LICENSE", folder / "LICENSE-FlashVSR-Plus.txt")
        for name in ("README_DE.md", "README_EN.md", "download_weights.py"):
            shutil.copy2(PREVIEW / name, folder / name)
        write_weight_manifest(folder)
        make_sample(folder, folder / "runtime" / "python.exe")
        archive = Path(shutil.make_archive(str(dist / NAME), "zip", stage, folder.name))
        shutil.rmtree(folder)
        with ZipFile(archive) as packaged:
            packaged.extractall(stage)
        verify_preview(folder)
    print(f"Verified extracted preview: {archive.name} ({archive.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
