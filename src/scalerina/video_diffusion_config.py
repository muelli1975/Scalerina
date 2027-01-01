"""Pinned upstream sources for Scalerina's optional video restorers."""
from dataclasses import dataclass

import recavsr_setup
from cuda_runtime import model_python


RECAVSR = "recavsr"
FASTVR_FILES = (
    ("dit-00001-of-00002.safetensors", 4_999_833_768,
     "3ee2e04dda3932b64da461eaa683979321e32f6d4892cba599b5008cda8fa6c2"),
    ("dit-00002-of-00002.safetensors", 4_999_825_776,
     "ee08c640bbb51683518457f2a8d2077a70d6667d8742057236afe6186f6ecca9"),
    ("vae.safetensors", 472_000_256,
     "ff1fe34b5824067e7c42f80b2519d919e09ca300f44268ffdd6e0be1d903c309"),
    ("LICENSE", 11_357,
     "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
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
        tuple(name for name, _, _ in FASTVR_FILES),
        ("diffsynth==2.1.0", "einops==0.8.2", "imageio-ffmpeg==0.6.0",
         "opencv-python-headless==4.12.0.88", "scipy==1.16.3"),
    ),
    RECAVSR: VideoModel(
        recavsr_setup.REPO, recavsr_setup.REVISION, recavsr_setup.INT8_REPO,
        recavsr_setup.INT8_REVISION, tuple(name for name, *_ in recavsr_setup.WEIGHTS),
        recavsr_setup.PACKAGES,
    ),
}


def video_model_paths(app_dir, method):
    model = VIDEO_MODELS[method]
    folder = app_dir / "models" / method
    if method == RECAVSR:
        runtime = app_dir / "_internal" / method / ("runtime-" + model.commit[:12])
        return runtime, runtime / "source", folder / ("weights-" + model.revision)
    runtime = folder / ("runtime-" + model.commit[:12])
    source = runtime / (model.source.rsplit("/", 1)[-1] + "-" + model.commit)
    return runtime, source, folder / ("weights-" + model.revision)


def video_worker_command(app_dir, root, method, command, *args):
    runtime, source, _ = video_model_paths(app_dir, method)
    return [str(model_python(runtime / "python")), "-I", "-u",
            str(root / "video_diffusion_worker.py"), command, method, str(source),
            *map(str, args)]
