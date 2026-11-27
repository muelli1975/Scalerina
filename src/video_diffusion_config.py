"""Pinned upstream sources for Scalerina's optional video restorers."""
from dataclasses import dataclass

import recavsr_setup
import sparkvsr_setup
from cuda_runtime import model_python


RECAVSR = "recavsr"
SPARKVSR = "sparkvsr"
FASTVR_FILES = (
    ("dit-00001-of-00002.safetensors", 4_999_833_768),
    ("dit-00002-of-00002.safetensors", 4_999_825_776),
    ("vae.safetensors", 472_000_256),
    ("LICENSE", 11_357),
)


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
        tuple(name for name, _ in FASTVR_FILES),
        ("diffsynth==2.1.0", "einops==0.8.2", "imageio-ffmpeg==0.6.0",
         "opencv-python-headless==4.12.0.88", "scipy==1.16.3"),
    ),
    RECAVSR: VideoModel(
        recavsr_setup.REPO, recavsr_setup.REVISION, recavsr_setup.INT8_REPO,
        recavsr_setup.INT8_REVISION, tuple(name for name, *_ in recavsr_setup.WEIGHTS),
        recavsr_setup.PACKAGES,
    ),
    SPARKVSR: VideoModel(
        sparkvsr_setup.REPO, sparkvsr_setup.REVISION, sparkvsr_setup.WEIGHT_REPO,
        sparkvsr_setup.WEIGHT_REVISION, tuple(name for name, *_ in sparkvsr_setup.WEIGHTS),
        sparkvsr_setup.PACKAGES,
    ),
}


def video_model_paths(app_dir, method):
    model = VIDEO_MODELS[method]
    folder = app_dir / "models" / method
    if method in (RECAVSR, SPARKVSR):
        runtime_id = model.commit[:12]
        if method == SPARKVSR:
            runtime_id += "-" + model.revision[:12] + "-clearreality"
        runtime = app_dir / "_internal" / method / ("runtime-" + runtime_id)
        return runtime, runtime / "source", folder / ("weights-" + model.revision)
    runtime = folder / ("runtime-" + model.commit[:12])
    source = runtime / (model.source.rsplit("/", 1)[-1] + "-" + model.commit)
    return runtime, source, folder / ("weights-" + model.revision)


def video_worker_command(app_dir, root, method, command, *args):
    runtime, source, _ = video_model_paths(app_dir, method)
    return [str(model_python(runtime / "python")), "-I", "-u",
            str(root / "video_diffusion_worker.py"), command, method, str(source),
            *map(str, args)]
