"""Locate the shared app-local CUDA build of PyTorch and its model environments."""
from pathlib import Path


TORCH = ("torch==2.14.1+cu132", "torchvision==0.29.1+cu132")
TRITON = "triton-windows==3.8.0.post29"
INDEX = "https://download.pytorch.org/whl/cu132"


def shared_python(app_dir):
    return app_dir / "_internal" / "runtime" / "torch-2.14.1-cu132" / "python.exe"


def model_python(environment):
    return environment / "Scripts" / "python.exe"


def model_environment_ready(environment, python):
    if not model_python(environment).is_file() or not (environment / "ready").is_file():
        return False
    try:
        settings = (environment / "pyvenv.cfg").read_text(encoding="utf-8")
    except OSError:
        return False
    home = next((line.partition("=")[2].strip() for line in settings.splitlines()
                 if line.partition("=")[0].strip() == "home"), "")
    return bool(home) and Path(home) == python.parent
