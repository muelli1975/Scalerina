"""Run the pinned RelayVSR streaming runtime using the Comfy-Org INT8 weights."""
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from time import monotonic
from types import ModuleType


WAN_COMPONENTS = {
    "head.head": "proj_out",
    "head.modulation": "scale_shift_table",
    "lq_proj_in.linear": "lq_proj.out_proj",
    "text_embedding.0": "condition_embedder.text_embedder.linear_1",
    "text_embedding.2": "condition_embedder.text_embedder.linear_2",
    "time_embedding.0": "condition_embedder.time_embedder.linear_1",
    "time_embedding.2": "condition_embedder.time_embedder.linear_2",
    "time_projection.1": "condition_embedder.time_proj",
    "positive_conditioning": "prompt_embeds",
}
WAN_BLOCK_COMPONENTS = {
    "norm3": "norm2",
    "modulation": "scale_shift_table",
    "ffn.0": "ffn.net.0.proj",
    "ffn.2": "ffn.net.2",
}
for group, attention in (("self_attn", "attn1"), ("cross_attn", "attn2")):
    for component, name in (("q", "to_q"), ("k", "to_k"), ("v", "to_v"),
                            ("o", "to_out.0"), ("norm_q", "norm_q"), ("norm_k", "norm_k")):
        WAN_BLOCK_COMPONENTS[f"{group}.{component}"] = f"{attention}.{name}"


def streaming_checkpoint_key(key):
    if key.startswith("lq_proj_in.") and not key.startswith("lq_proj_in.linear."):
        return key.replace("lq_proj_in.", "lq_proj.", 1)
    prefix = ""
    components = WAN_COMPONENTS
    if key.startswith("blocks."):
        group, block, key = key.split(".", 2)
        prefix = f"{group}.{block}."
        components = WAN_BLOCK_COMPONENTS
    component, _, suffix = key.rpartition(".")
    if component in components:
        return prefix + components[component] + "." + suffix
    return prefix + components.get(key, key)


class StreamingCheckpoint:
    """Expose Diffusers-style Wan keys without rewriting the downloaded tensor file."""

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.keys_by_name = {streaming_checkpoint_key(key): key for key in checkpoint.keys()}

    def keys(self):
        return self.keys_by_name.keys()

    def metadata(self):
        return self.checkpoint.metadata()

    def get_slice(self, name):
        return self.checkpoint.get_slice(self.keys_by_name[name])

    def get_tensor(self, name):
        tensor = self.checkpoint.get_tensor(self.keys_by_name[name])
        if name in {"lq_proj.norm1.weight", "lq_proj.norm2.weight"}:
            # Comfy stores these as channel vectors. The streaming backend
            # multiplies them into NCHW activations and expects spatial axes.
            return tensor.reshape(-1, 1, 1)
        return tensor


def load_backend(source):
    sys.path.insert(0, str(source.parent / "comfy-source"))
    from comfy.quant_ops import get_layout_class
    from safetensors import safe_open

    if get_layout_class("TensorWiseINT8Layout") is None:
        raise RuntimeError("The RelayVSR INT8 runtime is unavailable.")
    # Load just the inference modules. The upstream package entry point registers UI nodes.
    package = ModuleType("scalerina_relay_runtime")
    package.__path__ = [str(source)]
    sys.modules[package.__name__] = package
    backend = import_module(f"{package.__name__}.runtime")
    checkpoints = import_module(f"{package.__name__}.checkpoints")

    @contextmanager
    def open_checkpoint(path, **options):
        with safe_open(path, **options) as checkpoint:
            yield StreamingCheckpoint(checkpoint) if Path(path).parent.name == "diffusion_models" else checkpoint

    backend.safe_open = checkpoints.safe_open = open_checkpoint
    return backend, checkpoints


def read_rgb_frames(source, width, height, ffmpeg):
    import torch

    size = width * height * 3
    args = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-i", source,
            "-map", "0:v:0", "-an", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
            "-c:v", "rawvideo", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as decoder:
        try:
            while data := decoder.stdout.read(size):
                if len(data) != size:
                    raise RuntimeError("FFmpeg returned a partial RelayVSR input frame.")
                yield torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(height, width, 3).permute(2, 0, 1)
            if decoder.wait():
                raise RuntimeError(f"The RelayVSR input decoder exited with code {decoder.returncode}.")
        finally:
            if decoder.poll() is None:
                decoder.kill()
                decoder.wait()


def render(backend_modules, weights, source, width, height, writer):
    import torch

    backend, checkpoints = backend_modules
    bundle = checkpoints.BundleInfo(weights,
        weights / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors",
        weights / "vae" / "relayvsr_flash_vae_x2_fp32.safetensors", 2)
    # The upstream streaming backend recommends offloading on GPUs below 32 GiB.
    offload = torch.cuda.get_device_properties(0).total_memory < 32 * (2 ** 30)
    model = backend.RelayVSREngine(bundle, offload=offload)
    frames = read_rgb_frames(source, width, height, writer.ffmpeg)
    try:
        with torch.inference_mode():
            model.load()
            print("\nscalerina_stage=processing", flush=True)
            last_report = 0.0
            for frame in model.restore(frames, seed=42, sr_ratio=2, chunk_len=16):
                height, width = frame.shape[:2]
                writer.write((width, height), frame.tobytes())
                if monotonic() - last_report >= 0.25:
                    writer.report()
                    last_report = monotonic()
        writer.report()
        writer.close()
    finally:
        frames.close()
        writer.close(commit=False)
        model.free()
