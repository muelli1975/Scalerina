"""Pinned sources and weights for the experimental SeedVR2 3B Q8_0 backend."""

REPO = "numz/ComfyUI-SeedVR2_VideoUpscaler"
REVISION = "f7362118d67db1045f4374428a0f5c814c7d0b7a"
WEIGHTS_REVISION = "6976119d8d33fd832a2655d214280922c97d0fc5"
DIT = "seedvr2_ema_3b-Q8_0.gguf"
DIT_Q4 = "seedvr2_ema_3b-Q4_K_M.gguf"
VAE = "ema_vae_fp16.safetensors"
WEIGHTS = (
    (DIT, f"AInVFX/SeedVR2_comfyUI/resolve/{WEIGHTS_REVISION}/{DIT}", 3_660_613_984,
     "be0d60083a2051a265eb4b77f28edf494e6db67ffc250216f32b72292e5cbd96"),
    (VAE, f"numz/SeedVR2_comfyUI/resolve/fe8e9b5aa8fbc81e0b70d13a4d0f9da619152365/{VAE}", 501_324_814,
     "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1"),
)
Q4_WEIGHT = (DIT_Q4, f"AInVFX/SeedVR2_comfyUI/resolve/{WEIGHTS_REVISION}/{DIT_Q4}", 1_995_344_224,
             "e665e3909de1a8c88a69c609bca9d43ff5a134647face2ce4497640cc3597f0e")


def weights_for(dit):
    if dit == DIT:
        return WEIGHTS
    if dit == DIT_Q4:
        return Q4_WEIGHT, WEIGHTS[1]
    raise ValueError(f"Unknown SeedVR2 checkpoint: {dit}")


MEMBERS = ("src", "configs_3b", "configs_7b", "inference_cli.py", "neg_emb.pt", "pos_emb.pt", "LICENSE", "pyproject.toml")
# Direct dependencies follow the pinned upstream pyproject. The shared CUDA
# torch/torchvision versions are constrained by Scalerina's installer.
PACKAGES = (
    "safetensors==0.7.0", "numpy==2.4.1", "tqdm==4.67.1", "psutil==7.2.2",
    "einops==0.8.2", "omegaconf==2.4.0", "diffusers==0.36.0",
    "peft==0.18.0", "transformers==4.57.3", "rotary-embedding-torch==0.8.9",
    "opencv-python-headless==4.13.0.92", "gguf==0.17.1", "matplotlib==3.10.8",
    "huggingface_hub==0.36.0", "accelerate==1.12.0",
)
# Provisional low-memory settings, to be verified on a real NVIDIA GPU.
PART_FRAMES = 33
CONTEXT_FRAMES = 4
BATCH_FRAMES = 5
CHUNK_FRAMES = 9
TEMPORAL_OVERLAP = 2
