"""Pinned upstream sources for Scalerina's optional video restorers."""
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoModel:
    source: str
    commit: str
    weights: str
    revision: str
    files: tuple[str, ...]
    requirements: tuple[str, ...]


VIDEO_MODELS = {
    "fastvr": VideoModel(
        "chenxx89/FastVR", "8ec7519165654e283d24064a8c54e3d91cf8ba7c",
        "chenxx89/FastVR", "d772807",
        ("dit-00001-of-00002.safetensors", "dit-00002-of-00002.safetensors",
         "vae.safetensors", "LICENSE"),
        ("diffsynth==2.1.0", "einops==0.8.2", "imageio-ffmpeg==0.6.0",
         "opencv-python-headless==4.12.0.88", "scipy==1.16.3"),
    ),
    "swiftvr": VideoModel(
        "H-oliday/SwiftVR", "4fb82651efee06a90ac47fd2d9af2f632e84ab45",
        "H-oliday/SwiftVR", "5e89ae51d17b564b40cb14029002b48a83c2ff50",
        ("reae.safetensors", "prompt_embedding.safetensors", "transformer/config.json",
         "transformer/diffusion_pytorch_model.safetensors", "README.md"),
        ("diffusers==0.36.0", "transformers==5.2.0", "accelerate==1.12.0",
         "safetensors==0.7.0", "numpy==1.26.4", "pillow==11.3.0", "einops==0.8.2",
         "decord==0.6.0", "imageio==2.37.2", "imageio-ffmpeg==0.6.0"),
    ),
}


def video_model_paths(app_dir, method):
    model = VIDEO_MODELS[method]
    folder = app_dir / "models" / method
    runtime = folder / ("runtime-" + model.commit[:12])
    source = runtime / (model.source.rsplit("/", 1)[-1] + "-" + model.commit)
    return runtime, source, folder / ("weights-" + model.revision)


def video_worker_command(app_dir, root, method, command, *args):
    runtime, source, _ = video_model_paths(app_dir, method)
    return [str(runtime / "python" / "python.exe"), "-I", "-u",
            str(root / "video_diffusion_worker.py"), command, method, str(source),
            *map(str, args)]
