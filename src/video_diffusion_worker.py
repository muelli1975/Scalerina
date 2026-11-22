"""Run optional video restorers in their portable Python environments."""
from pathlib import Path
import os
import sys


def swiftvr(source, weights, output, width, height):
    import decord
    import torch
    from PIL import Image
    from swiftvr import SwiftVRPipeline
    from swiftvr.io import ntchw_to_uint8_frames

    pipe = SwiftVRPipeline.from_pretrained(weights, device="cuda", dtype="bfloat16")
    session = pipe.stream(clip_len=4, resolution=(width, height))
    video = decord.VideoReader(source)
    output.mkdir()
    total, written = len(video), 0

    def save_frames(chunk):
        nonlocal written
        if chunk is None:
            return
        for frame in ntchw_to_uint8_frames(chunk)[:total - written]:
            written += 1
            Image.fromarray(frame).save(output / f"{written:06d}.png", compress_level=1)
        print(f"scalerina_frames={written}", flush=True)

    with torch.inference_mode():
        for start in range(0, total, 4):
            stop = min(start + 4, total)
            indexes = [min(i, stop - 1) for i in range(start, start + 4)]
            frames = video.get_batch(indexes).asnumpy()
            save_frames(session.step(torch.from_numpy(frames)))
        save_frames(session.flush())
    if written != total:
        raise RuntimeError(f"SwiftVR returned {written} frames for {total} inputs")


def main():
    command, method, repository, *args = sys.argv[1:]
    sys.path.insert(0, repository)
    if command == "download":
        from huggingface_hub import snapshot_download

        repo, revision, weights, *files = args
        snapshot_download(repo, revision=revision, local_dir=weights, allow_patterns=files,
                          token=False, max_workers=1)
        return

    if command == "check":
        from importlib import import_module

        import_module("fastvr.inference.runner" if method == "fastvr" else "swiftvr")
        return

    weights, source, folder, input_height, width, height, ffmpeg = args
    os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg
    os.environ["FFMPEG_PATH"] = ffmpeg
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA-capable NVIDIA GPU with native BF16 support is required")
    if method == "fastvr":
        from fastvr.infer import main as infer

        infer(["--ckpt_path", weights, "--input", source, "--output_dir", folder,
               "--upscale", str(int(height) / int(input_height)), "--streaming",
               "--low_memory", "on", "--save_formats", "png", "--png_name_mode", "index"])
    else:
        swiftvr(source, weights, Path(folder), int(width), int(height))


if __name__ == "__main__":
    main()
