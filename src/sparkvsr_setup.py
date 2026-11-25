"""Pinned SparkVSR Stage 2 sources and Diffusers BF16 weights."""

REPO = "taco-group/SparkVSR"
REVISION = "a082284b80005bb5615c0f5f5f5ed66650b1b1e7"
WEIGHT_REPO = "MonsterMMORPG/Wan_GGUF"
WEIGHT_REVISION = "5b52a50c3cb44d911d3036a025aca5d4621ddf1d"

PACKAGES = (
    "diffusers==0.36.0", "transformers==4.57.6", "accelerate==1.12.0",
    "huggingface-hub==0.36.0", "sentencepiece==0.2.1", "peft==0.18.1", "einops==0.8.2",
)

SOURCE_ROOT = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/ComfyUI-Spark/sparkvsr_wrapper"
WEIGHT_ROOT = f"https://huggingface.co/{WEIGHT_REPO}/resolve/{WEIGHT_REVISION}/SparkVSR-bf16"

SOURCES = (
    ("__init__.py", 56, "7eb2c42fb0a56bd3ca10aca4aa08112183b514da39b52c5199fc21331527ac86"),
    ("infer.py", 16607, "25103fc2d7617bdcee6749338122b307287884ea1ef28053383d94037063d406"),
    ("preprocess.py", 10572, "ded106b30686b4513ebc6bbd9bfe5ffff38a56f81f013fec24d0070540086993"),
    ("reference.py", 16826, "b30d91615a0aac96bc483d19d5c43efef322f47baa5734bd3772a1158b46142d"),
    ("pisasr_src/__init__.py", 261, "66d8bc786de0bc1f7e88b064ebccce13169cf90d942062f9e32812f1cb1347ca"),
    ("pisasr_src/pisasr_eval.py", 15005, "7482466401261acb836da644d0999befce1ce917ee035cf0a326410973b43a42"),
    ("pisasr_src/src/__init__.py", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("pisasr_src/src/models/__init__.py", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("pisasr_src/src/models/autoencoder_kl.py", 24915, "8c843ae25d2f453df12a5981a57060df28914b4d63ac8546f2542704150a7e39"),
    ("pisasr_src/src/models/unet_2d_condition.py", 67805, "b68892b4438bacd89020856a626050b39ea72b759c6a59f4e8e258eb066942e0"),
    ("pisasr_src/src/my_utils/__init__.py", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("pisasr_src/src/my_utils/devices.py", 3315, "2b51bc63afd173cc129459258b1b334c7b0ec1f9c36e44db9f2213412b6d4f1a"),
    ("pisasr_src/src/my_utils/vaehook.py", 31359, "94f8248f1f65707318bb92f4f47d43e4cdc4f4f5bdef9b5100e1485b47b31326"),
    ("pisasr_src/src/my_utils/wavelet_color_fix.py", 4482, "a315fcacf40cb160b38f0f4ce888de80eee28471080f5db2e64a67dc3893b379"),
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

PISA_CHECKPOINT = (
    "https://drive.usercontent.google.com/download?id=1PWFM5zUd6lNMOyKX64anvUXhKEOCrf8L&export=download&confirm=t",
    "pisa_sr.pkl", 32865445, "13502f7bde5e4e585f84f24c3d904d9c848e068bf89f984046fe87da81a391f6",
)
PISA_BASE = "https://huggingface.co/Manojb/stable-diffusion-2-1-base/resolve/0094d483a120f3f33dafbd187ea4aa60d10de75c"
PISA_WEIGHTS = (
    ("scheduler/scheduler_config.json", 346, "11ac5627d7df0fa344b875c4b5722b1767a8a2aa1684c2cf8b4d614300127234"),
    ("text_encoder/config.json", 613, "7e33bfc475f6cf76e69b28b101993ca834d1f22ff4d35caefde32d63d4f42fba"),
    ("text_encoder/model.safetensors", 1361597018, "cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c"),
    ("tokenizer/merges.txt", 524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    ("tokenizer/special_tokens_map.json", 460, "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6"),
    ("tokenizer/tokenizer_config.json", 807, "d562b18a0c6d32a168fce3d7a342fce64579ebacffb98fb71b0affc494fc32d8"),
    ("tokenizer/vocab.json", 1059962, "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
    ("unet/config.json", 911, "ce0c6d379e3b1d3e1f79338de70c80a1e36f17a6372439a8249b6fb0dfa1b608"),
    ("unet/diffusion_pytorch_model.safetensors", 3463726498, "6dfae3e5f7d459b50f4b0850ead945972c75bb0e1897628933e169eb43974214"),
    ("vae/config.json", 553, "424117cb534ce03497c41305ed868980123917b2b6abba4bbaa615e968772903"),
    ("vae/diffusion_pytorch_model.safetensors", 334643276, "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815"),
)
