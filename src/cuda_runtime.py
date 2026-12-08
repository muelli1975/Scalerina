"""Locate the shared app-local CUDA build of PyTorch and its model environments."""
import os
from pathlib import Path
import sys


TORCH = ("torch==2.14.1+cu132", "torchvision==0.29.1+cu132")
TRITON = "triton-windows==3.8.0.post29"
INDEX = "https://download.pytorch.org/whl/cu132"


def shared_python(app_dir):
    return app_dir / "_internal" / "runtime" / "torch-2.14.1-cu132" / "python.exe"


def model_python(environment):
    return environment / "Scripts" / "python.exe"


def configure_triton_toolchain():
    # Triton looks in the model venv's platlib, but Scalerina installs its
    # Windows wheel once, next to the shared interpreter.
    if os.name == "nt":
        package = Path(sys.base_prefix) / "Lib" / "site-packages" / "triton"
        compiler = package / "runtime" / "tcc" / "tcc.exe"
        if compiler.is_file():
            os.environ.setdefault("CC", str(compiler))
        toolkit = package / "backends" / "nvidia"
        if (toolkit / "bin" / "ptxas.exe").is_file():
            os.environ.setdefault("CUDA_HOME", str(toolkit))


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
