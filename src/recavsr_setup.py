"""Pinned runtime and INT8 model files for ReCaVSR."""
from pathlib import PurePosixPath
import shutil
from zipfile import ZipFile


REPO = "AmesianX/comfyui-recavsr"
REVISION = "831769467c89b35ee47926189ac8189be63883d1"
COMFY_REPO = "Comfy-Org/ComfyUI"
COMFY_REVISION = "2c75dc1b379a59e0880619d029607af5169a62ef"
INT8_REPO = "PedroMarinhoDev/ReCaVSR-ComfyUI"
INT8_REVISION = "2fffebd4413433ad4b8be7aec44b7fb60c897d6a"
MODEL_REPO = "kopper/ReCaVSR"
MODEL_REVISION = "9c874580eedeea516f31ee1f7c562a311dbf9cf7"
TRANSFORMER = "transformer_int8_convrot.safetensors"
DECODER = "flashdecoder.safetensors"
PROMPT = "prompt.safetensors"
TORCH = ("torch==2.14.1", "torchvision==0.29.1")
PACKAGES = (
    "comfy-aimdo==0.6.0", "comfy-kitchen==0.2.41", "triton-windows==3.8.0.post29",
    "av==17.1.0", "opencv-python-headless==4.13.0.92", "numpy==2.4.1",
    "einops==0.8.2", "safetensors==0.7.0", "psutil==7.2.2", "tqdm==4.67.1",
    "blake3==1.0.8", "pyyaml==6.0.3", "torchsde==0.2.6",
    "transformers==5.4.0", "sentencepiece==0.2.1",
)
ARCHIVES = (
    (REPO, REVISION, "454559495725f0589bc397c8fe7499fd581347e044f3398ccadf60c4dcbad717", 29_459_930,
     ("recavsr", "LICENSE", "LICENSE-APACHE", "NOTICE")),
    (COMFY_REPO, COMFY_REVISION, "1fec46fc59ab42aaf06d507ce75b9c5bee8e7d17eb4c3bb35079295a6c386cda", 13_636_861,
     ("comfy", "comfy_api", "comfy_execution", "folder_paths.py", "node_helpers.py", "LICENSE")),
)
WEIGHTS = (
    (TRANSFORMER, f"{INT8_REPO}/resolve/{INT8_REVISION}/recavsr/{TRANSFORMER}", 6_266_935_048,
     "70f77ac653a29dcab8cb8d5f5300acf27d9a3a45e9baf273fa4526fa43f66c9d"),
    (DECODER, f"{MODEL_REPO}/resolve/{MODEL_REVISION}/{DECODER}", 228_723_776,
     "f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8"),
    (PROMPT, f"{MODEL_REPO}/resolve/{MODEL_REVISION}/{PROMPT}", 4_194_392,
     "325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5"),
)


def unpack_runtime(archive, destination, members, check_cancel):
    """Extract only the modules and license files the worker uses."""
    with ZipFile(archive) as package:
        for item in package.infolist():
            relative = PurePosixPath(item.filename).parts[1:]
            if item.is_dir() or not relative or relative[0] not in members:
                continue
            if any(part == ".." or "\\" in part or ":" in part for part in relative):
                raise ValueError(f"Invalid runtime archive path: {item.filename}")
            check_cancel()
            path = destination.joinpath(*relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            with package.open(item) as source, path.open("wb") as output:
                shutil.copyfileobj(source, output)
