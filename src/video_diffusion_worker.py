"""Run optional video restorers in their portable Python environments."""
import json
import os
from pathlib import Path
import subprocess
import sys


class StreamingVideoWriter:
    """Send RGB frames directly to Scalerina's final encoder."""

    def __init__(self, target_path, _fps, _audio_source, *, ffmpeg, fps, width, height, quality, skip_context=0):
        self.target = Path(target_path)
        self.ffmpeg = ffmpeg
        self.fps = fps
        self.width, self.height = width, height
        self.quality = quality
        self.frame_count = 0
        self.skip_context = skip_context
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
            self.write(rgb.size, rgb.tobytes())
        self.report()

    def write(self, size, data):
        if self.frame_count < self.skip_context:
            self.frame_count += 1
            return
        if self.process is None:
            self.process = self.start_encoder(size)
        elif size != self.size:
            raise ValueError("The model changed the frame dimensions during encoding.")
        self.process.stdin.write(data)
        self.frame_count += 1

    def report(self):
        print(f"\nscalerina_frames={self.frame_count}", flush=True)

    def close(self, *, commit=True):
        process, self.process = self.process, None
        if process is None:
            if commit:
                raise RuntimeError("The model produced no frames.")
            return
        success = False
        if commit:
            print("\nscalerina_stage=encoding", flush=True)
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


def render_seedvr2(args, runner_cache, dit):
    from seedvr2_inference import render
    weights, source, folder, input_width, input_height, width, height, ffmpeg, fps, quality, skip_context, *extra = args
    os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg
    os.environ["FFMPEG_PATH"] = ffmpeg
    writer = StreamingVideoWriter(Path(folder) / Path(source).name, None, None,
        ffmpeg=ffmpeg, fps=fps, width=int(width), height=int(height), quality=quality, skip_context=int(skip_context))
    print("\nscalerina_stage=loading" if not runner_cache else "\nscalerina_stage=processing", flush=True)
    render(Path(weights), source, writer, runner_cache=runner_cache, dit=dit)
    return writer.frame_count


def main():
    command, method, repository, *args = sys.argv[1:]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from video_diffusion_config import RECAVSR, SEEDVR2_METHODS, VIDEO_MODELS, seedvr2_dit
    if method not in VIDEO_MODELS:
        raise ValueError(f"Unknown video model: {method}")
    sys.path.insert(0, repository)
    if command == "serve" and method in SEEDVR2_METHODS:
        from worker_session import serve_requests
        runner_cache = {}
        serve_requests(lambda payload: render_seedvr2(payload["args"], runner_cache, seedvr2_dit(method)))
        return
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

    if command == "check-import" and method in SEEDVR2_METHODS:
        from seedvr2_inference import check_runtime
        check_runtime(require_cuda=False)
        return

    if command == "check":
        from importlib import import_module

        if method == RECAVSR:
            import_module("recavsr_inference").check_runtime(Path(repository))
        elif method in SEEDVR2_METHODS:
            import_module("seedvr2_inference").check_runtime()
        else:
            import_module("fastvr.inference.runner")
        return

    weights, source, folder, input_width, input_height, width, height, ffmpeg, fps, quality, skip_context, *extra = args
    os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg
    os.environ["FFMPEG_PATH"] = ffmpeg
    encoder = dict(ffmpeg=ffmpeg, fps=fps, width=int(width), height=int(height), quality=quality,
                   skip_context=int(skip_context))
    if method == RECAVSR:
        from recavsr_inference import render

        print("\nscalerina_stage=loading", flush=True)
        count, cuts_path = extra
        cuts = json.loads(Path(cuts_path).read_text(encoding="utf-8"))
        writer = StreamingVideoWriter(Path(folder) / Path(source).name, None, None, **encoder)
        render(Path(repository), Path(weights), source, int(count), writer, cuts)
        return

    if method in SEEDVR2_METHODS:
        render_seedvr2(args, {}, seedvr2_dit(method))
        return

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA-capable NVIDIA GPU with native BF16 support is required")
    print("\nscalerina_stage=loading", flush=True)
    from fastvr.infer import main as infer
    from fastvr.inference import streaming

    # The pinned FastVR streaming path passes RGB images here after color correction.
    def open_writer(*writer_args):
        print("\nscalerina_stage=processing", flush=True)
        return StreamingVideoWriter(*writer_args, **encoder)

    streaming.StreamingVideoWriter = open_writer
    infer(["--ckpt_path", weights, "--input", source, "--output_dir", folder,
           "--upscale", str(int(height) / int(input_height)), "--streaming",
           "--low_memory", "auto", "--save_formats", "mp4"])


if __name__ == "__main__":
    main()
