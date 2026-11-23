"""Pinned runtime inputs and the lossless RGB writer used by FlashVSR+ Turbo."""
import shutil

REVISION = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
SOURCE_URL = f"https://codeload.github.com/OpenImagingLab/FlashVSR_Plus/zip/{REVISION}"
SOURCE_SIZE = 8943306
SOURCE_SHA256 = "f67fb7632222063cd490a8ef1a359f2f7828a06e6f8b67ca7bb95a6d636bc3ad"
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


def arrange_sources(directory, stage):
    upstream = directory / f"FlashVSR_Plus-{REVISION}"
    for name in ("inference", "models", "model_io", "flashvsr_plus", "prompt_tensor"):
        (upstream / name).rename(stage / name)
    shutil.copy2(upstream / "LICENSE", stage / "LICENSE-FlashVSR-Plus.txt")
    operator = upstream / "operators" / "flashvsr_attn"
    site = stage / "runtime" / "Lib" / "site-packages"
    shutil.copytree(operator / "flashvsr_attn", site / "flashvsr_attn")
    shutil.copy2(operator / "UPSTREAM.md", site / "flashvsr_attn" / "UPSTREAM.md")

    # Preserve RGB through the intermediate; Scalerina removes padding and
    # encodes the final H.264 video at the chosen quality.
    output = stage / "inference" / "output.py"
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
