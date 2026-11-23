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
    cuda: str = "cu128"
    quantization_source: tuple[str, str] | None = None
    weights_size: int | None = None


VIDEO_MODELS = {
    "fastvr": VideoModel(
        "chenxx89/FastVR", "8ec7519165654e283d24064a8c54e3d91cf8ba7c",
        "chenxx89/FastVR", "d772807",
        ("dit-00001-of-00002.safetensors", "dit-00002-of-00002.safetensors",
         "vae.safetensors", "LICENSE"),
        ("diffsynth==2.1.0", "einops==0.8.2", "imageio-ffmpeg==0.6.0",
         "opencv-python-headless==4.12.0.88", "scipy==1.16.3"),
    ),
    "relayvsr": VideoModel(
        "bbaudio-2025/Comfyui-Relay-VSR", "a9dd62a77c9ba0ab16fd0ed5eb7ecb2297ace5d2",
        "Comfy-Org/RelayVSR", "202c35eb0a5bb64b7017d5a09ea9acea87b7a081",
        ("diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
         "vae/relayvsr_flash_vae_x2_fp32.safetensors"),
        ("numpy==2.4.1", "safetensors==0.7.0", "packaging==26.0", "comfy-kitchen==0.2.41"),
        cuda="cu130",
        quantization_source=("Comfy-Org/ComfyUI", "a277b5bf213e8a44fa34817b7770b54f86ef4cea"),
        weights_size=5_163_295_248 + 127_759_464,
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
