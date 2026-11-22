"""Run optional video restorers in their portable Python environments."""
import json
import os
from pathlib import Path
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
            frames = video.get_batch(indexes)
            # SwiftVR sets Decord's Torch bridge when importing its video I/O.
            if not torch.is_tensor(frames):
                frames = torch.from_numpy(frames.asnumpy())
            save_frames(session.step(frames))
        save_frames(session.flush())
    if written != total:
        raise RuntimeError(f"SwiftVR returned {written} frames for {total} inputs")


def main():
    command, method, repository, *args = sys.argv[1:]
    sys.path.insert(0, repository)
    if command == "download":
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import tqdm

        repo, revision, weights, *files = args
        for filename in files:
            print("scalerina_weight=" + json.dumps(filename), flush=True)

            class DownloadProgress(tqdm):
                def display(self, msg=None, pos=None):
                    if self.unit == "B" and not self.desc.endswith(": downloading bytes"):
                        progress = (filename, int(self.n), int(self.total) if self.total else None)
                        print("scalerina_download=" + json.dumps(progress), flush=True)

            hf_hub_download(repo, filename, revision=revision, local_dir=weights,
                            token=False, tqdm_class=DownloadProgress)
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
               "--low_memory", "auto", "--save_formats", "png", "--png_name_mode", "index"])
    else:
        swiftvr(source, weights, Path(folder), int(width), int(height))


if __name__ == "__main__":
    main()
