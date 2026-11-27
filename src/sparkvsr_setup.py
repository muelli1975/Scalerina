"""Pinned SparkVSR Stage 2 sources and Diffusers BF16 weights."""

REPO = "taco-group/SparkVSR"
REVISION = "a082284b80005bb5615c0f5f5f5ed66650b1b1e7"
WEIGHT_REPO = "MonsterMMORPG/Wan_GGUF"
WEIGHT_REVISION = "5b52a50c3cb44d911d3036a025aca5d4621ddf1d"

PACKAGES = (
    "diffusers==0.36.0", "transformers==4.57.6", "accelerate==1.12.0",
    "huggingface-hub==0.36.0", "sentencepiece==0.2.1", "peft==0.18.1", "einops==0.8.2",
    "onnxruntime==1.32.0",
)

SOURCE_ROOT = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/ComfyUI-Spark/sparkvsr_wrapper"
WEIGHT_ROOT = f"https://huggingface.co/{WEIGHT_REPO}/resolve/{WEIGHT_REVISION}/SparkVSR-bf16"

SOURCES = (
    ("__init__.py", 56, "7eb2c42fb0a56bd3ca10aca4aa08112183b514da39b52c5199fc21331527ac86"),
    ("infer.py", 16607, "25103fc2d7617bdcee6749338122b307287884ea1ef28053383d94037063d406"),
    ("preprocess.py", 10572, "ded106b30686b4513ebc6bbd9bfe5ffff38a56f81f013fec24d0070540086993"),
)

WEIGHTS = (
    ("LICENSE", 5704, "f1702a540abe80caa3458a4eb539d8a138ffeab99d971d14a99083726814037e"),
    ("model_index.json", 423, "cf8378a2d8f65b1484764dd4d9e65ef650f0fb58d9abf674be11b9d26e77fa94"),
    ("scheduler/scheduler_config.json", 482, "8c821359b9f0d625d87d0c9f095343e2c790acdf89b622dd020a2241647090ae"),
    ("text_encoder/config.json", 781, "2b64ff3ea7f74ae9b2019daa8d48fc7b89685bdaad548ce541378e22934c3b07"),
    ("text_encoder/model.safetensors", 9524648760, "76b10821783a8a02291d15f1d8ca5bce810e1d5fe76a8313e42cdf839d5d93d9"),
    ("tokenizer/added_tokens.json", 2593, "ea5a91a3234f66ea642c8e672d67f0f493759a9bee6910ae304ea9b9492118b5"),
    ("tokenizer/special_tokens_map.json", 2543, "7a1985a994c41886db38c719d2a3d2f40606663cc19d7c5d6a85d349320e06d2"),
    ("tokenizer/spiece.model", 791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    ("tokenizer/tokenizer_config.json", 20617, "9c4f8a92630f7c6cc082831b291d6f46f18455d69d1a2a52c9b5f5303ab01469"),
    ("transformer/config.json", 872, "d12248f8e683cb4b619c6444e0d9d798c4a6e2fecf6b4e3d5b619ad4e93c2936"),
    ("transformer/diffusion_pytorch_model.safetensors", 11143307128, "f9841377eb04e940fc081658cbe2ae06ec1935494d7bb0b279711b9b08abb13f"),
    ("vae/config.json", 871, "cdc0a3c6c363878ad18920842b001fd16e7d65dceb1810d30a694be062e77e91"),
    ("vae/diffusion_pytorch_model.safetensors", 862388596, "a410e48d988c8224cef392b68db0654485cfd41f345f4a3a81d3e6b765bb995e"),
)
