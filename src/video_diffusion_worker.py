"""Run optional video restorers in their portable Python environments."""
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys


class StreamingVideoWriter:
    """Send decoded FastVR RGB frames directly to Scalerina's final encoder."""

    def __init__(self, target_path, _fps, _audio_source, *, ffmpeg, fps, width, height, quality):
        self.target = Path(target_path)
        self.ffmpeg = ffmpeg
        self.fps = fps
        self.width, self.height = width, height
        self.quality = quality
        self.frame_count = 0
        self.process = None
        self.size = None

    def start_encoder(self, size):
        self.target.parent.mkdir(parents=True, exist_ok=True)
        filters = (f"scale={self.width}:{self.height}:flags=accurate_rnd+bilinear:in_range=pc:"
                   "out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1")
        self.size = size
        return subprocess.Popen([
            self.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
            "-framerate", self.fps, "-i", "pipe:0", "-an", "-vf", filters,
            "-c:v", "libx264", "-preset", "medium", "-crf", self.quality, "-profile:v", "high",
            "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
            "-color_trc", "bt709", str(self.target),
        ], stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def append(self, frames):
        for frame in frames:
            rgb = frame.convert("RGB")
            if self.process is None:
                self.process = self.start_encoder(rgb.size)
            elif rgb.size != self.size:
                raise ValueError("FastVR changed the frame dimensions during encoding.")
            self.process.stdin.write(rgb.tobytes())
            self.frame_count += 1
        print(f"\nscalerina_frames={self.frame_count}", flush=True)

    def close(self, *, commit=True):
        process, self.process = self.process, None
        if process is None:
            if commit:
                raise RuntimeError("FastVR produced no frames.")
            return
        success = False
        try:
            if not commit and process.poll() is None:
                process.kill()
            try:
                process.stdin.close()
            except BrokenPipeError:
                if commit:
                    raise
            code = process.wait()
            if commit and code:
                raise RuntimeError(f"FFmpeg exited with code {code}.")
            success = commit
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if not success:
                self.target.unlink(missing_ok=True)


def main():
    command, method, repository, *args = sys.argv[1:]
    if method != "fastvr":
        raise ValueError(f"Unknown video model: {method}")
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

        import_module("fastvr.inference.runner")
        return

    weights, source, folder, input_height, width, height, ffmpeg, fps, quality = args
    os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg
    os.environ["FFMPEG_PATH"] = ffmpeg
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA-capable NVIDIA GPU with native BF16 support is required")
    from fastvr.infer import main as infer
    from fastvr.inference import streaming

    # The pinned FastVR streaming path passes RGB images here after color correction.
    streaming.StreamingVideoWriter = partial(
        StreamingVideoWriter, ffmpeg=ffmpeg, fps=fps, width=int(width), height=int(height),
        quality=quality,
    )
    infer(["--ckpt_path", weights, "--input", source, "--output_dir", folder,
           "--upscale", str(int(height) / int(input_height)), "--streaming",
           "--low_memory", "auto", "--save_formats", "mp4"])


if __name__ == "__main__":
    main()
