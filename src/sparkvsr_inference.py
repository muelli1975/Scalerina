"""Restore bounded video windows with SparkVSR and PiSA-SR references."""
from contextlib import contextmanager
import gc
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace


def check_runtime():
    import torch
    from accelerate import cpu_offload
    from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler, CogVideoXTransformer3DModel
    from transformers import T5EncoderModel, T5Tokenizer
    from sparkvsr_wrapper.infer import run_sparkvsr
    from sparkvsr_wrapper.pisasr_src import PiSASR_eval

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("SparkVSR requires an NVIDIA GPU with CUDA and native BF16 support.")
    torch.zeros(1, device="cuda", dtype=torch.bfloat16).add_(1)
    print(torch.cuda.get_device_name(), flush=True)


def empty_prompt_embedding(weights, device):
    import torch
    from accelerate import cpu_offload
    from safetensors import SafetensorError
    from safetensors.torch import load_file, save_file
    from transformers import T5EncoderModel, T5Tokenizer

    cache = weights / "empty-prompt-bf16.safetensors"
    if cache.is_file():
        try:
            embedding = load_file(cache)["prompt_embedding"]
            if embedding.shape == (1, 226, 4096) and embedding.dtype == torch.bfloat16:
                return embedding
        except (SafetensorError, OSError, KeyError):
            pass
    print("SparkVSR: encoding empty prompt", flush=True)
    tokenizer = T5Tokenizer.from_pretrained(weights / "tokenizer", local_files_only=True)
    encoder = T5EncoderModel.from_pretrained(weights / "text_encoder", local_files_only=True,
                                              dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    cpu_offload(encoder, device)
    tokens = tokenizer("", padding="max_length", max_length=226, truncation=True,
                       add_special_tokens=True, return_tensors="pt").input_ids
    with torch.inference_mode():
        embedding = encoder(tokens.to(device, non_blocking=True))[0].cpu().contiguous()
    temporary = None
    try:
        with NamedTemporaryFile(dir=weights, prefix=".empty-prompt-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
        save_file({"prompt_embedding": embedding}, temporary)
        temporary.replace(cache)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return embedding


def load_model(weights, device):
    import torch
    from accelerate import cpu_offload
    from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler, CogVideoXTransformer3DModel

    prompt = empty_prompt_embedding(weights, device)
    precision = dict(torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    print("SparkVSR: loading Stage 2 BF16 transformer", flush=True)
    transformer = CogVideoXTransformer3DModel.from_pretrained(weights / "transformer", **precision).eval()
    cpu_offload(transformer, device)
    print("SparkVSR: loading video VAE", flush=True)
    vae = AutoencoderKLCogVideoX.from_pretrained(weights / "vae", **precision).to(device).eval()
    vae.enable_slicing()
    vae.enable_tiling()
    scheduler = CogVideoXDPMScheduler.from_pretrained(weights / "scheduler", local_files_only=True,
                                                      timestep_spacing="trailing")
    return SimpleNamespace(transformer=transformer, vae=vae, scheduler=scheduler, device=device,
                           dtype=torch.bfloat16), prompt


def video_windows(stream, count, frame_bytes, cuts, window_size, overlap):
    """Read each source frame once and restart the temporal context at cuts."""
    first = 0
    for end in (*sorted({cut for cut in cuts if 0 < cut < count}), count):
        context = b""
        while first < end:
            context_count = len(context) // frame_bytes
            fresh = min(end - first, window_size - context_count)
            new = stream.read(fresh * frame_bytes)
            if len(new) != fresh * frame_bytes:
                raise RuntimeError("FFmpeg returned an incomplete SparkVSR input window.")
            window = context + new
            yield window, context_count
            context = window[-overlap * frame_bytes:] if overlap else b""
            first += fresh


def restore_window(raw, width, height, reference_index, reference_pixels, output_size, tile, pipe, prompt):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from sparkvsr_wrapper.infer import run_sparkvsr

    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    pixels = torch.from_numpy(frames.astype(np.float32)).permute(0, 3, 1, 2).div_(255)
    reference = torch.from_numpy(reference_pixels).permute(2, 0, 1).unsqueeze(0).float().div_(255)

    target_w, target_h = output_size
    padding = (0, -target_w % 16, 0, -target_h % 16)
    size = (target_h, target_w)
    video = F.interpolate(pixels, size=size, mode="bilinear", align_corners=False)
    video = F.pad(video, padding, mode="replicate").mul_(2).sub_(1)
    if reference.shape[-2:] != size:
        reference = F.interpolate(reference, size=size, mode="bilinear", align_corners=False)
    reference = F.pad(reference, padding, mode="replicate")[0].mul_(2).sub_(1)
    extra = -(len(video) - 1) % 8
    if extra:
        video = torch.cat((video, video[-1:].expand(extra, -1, -1, -1)))
    video = video.transpose(0, 1).unsqueeze(0).contiguous()

    padded_h, padded_w = video.shape[-2:]
    tiles = (min(tile, padded_h), min(tile, padded_w)) if max(padded_h, padded_w) > tile else (0, 0)
    output = run_sparkvsr(pipe=pipe, video=video, ref_frames_list=[reference], ref_indices=[reference_index],
                          chunk_len=0, overlap_t=0, tile_size_hw=tiles, overlap_hw=(32, 32),
                          ref_guidance_scale=1.0, noise_step=0, sr_noise_step=399, prompt="",
                          empty_prompt_embedding=prompt)
    output = output[0, :, reference_index:len(frames), :target_h, :target_w]
    if not torch.isfinite(output).all():
        raise RuntimeError("SparkVSR returned non-finite pixels.")
    return output.permute(1, 2, 3, 0).clamp_(0, 1).mul_(255).round_().to(torch.uint8).contiguous().numpy()


@contextmanager
def decode_windows(ffmpeg, source, count, frame_bytes, cuts, window):
    args = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-i", source,
            "-map", "0:v:0", "-an", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    with subprocess.Popen(args, stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as decoder:
        try:
            yield video_windows(decoder.stdout, count, frame_bytes, cuts, window, 4)
            if decoder.stdout.read(1) or decoder.wait():
                raise RuntimeError("FFmpeg returned an unexpected SparkVSR frame count.")
        finally:
            if decoder.poll() is None:
                decoder.kill()


def prepare_references(weights, windows, width, height, directory):
    import torch
    from PIL import Image
    from torchvision.transforms import ToPILImage, ToTensor
    from sparkvsr_wrapper import reference

    config = dict(sd_model_path=str(weights / "pisa-base"), checkpoint_path=str(weights / "pisa_sr.pkl"), gpu_id="0")
    print("scalerina_stage=reference_loading", flush=True)
    model = reference._load_pisasr_model_inline(config)
    convert = ToTensor()
    to_image = ToPILImage()
    frame_bytes = width * height * 3
    try:
        print("scalerina_stage=references", flush=True)
        with torch.inference_mode():
            for index, (raw, context) in enumerate(windows):
                start = context * frame_bytes
                image = Image.frombytes("RGB", (width, height), raw[start:start + frame_bytes])
                image = image.resize((width * 4 // 8 * 8, height * 4 // 8 * 8), Image.Resampling.LANCZOS)
                print(f"PiSA-SR: restoring reference {index + 1} ({image.width}×{image.height})", flush=True)
                tensor = convert(image).unsqueeze(0).to(model.device).mul_(2).sub_(1)
                _, output = model(model.args.default, tensor, prompt="")
                if not torch.isfinite(output).all():
                    raise RuntimeError("PiSA-SR returned non-finite pixels.")
                to_image(output[0].float().cpu().mul_(0.5).add_(0.5).clamp_(0, 1)).save(directory / f"{index}.png")
                print(f"PiSA-SR: reference {index + 1} saved", flush=True)
    finally:
        reference._PISASR_MODEL_CACHE.clear()


def render(weights, source, width, height, count, cuts, writer):
    import numpy as np
    from PIL import Image
    import torch

    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    vram = torch.cuda.get_device_properties(device).total_memory
    small_gpu = vram <= 12 * 2**30
    window, tile = (17, 512) if small_gpu else (25, 768)
    print(f"SparkVSR: window={window} tile={tile} cuts={len(cuts)}", flush=True)
    decoder_args = (writer.ffmpeg, source, count, width * height * 3, cuts, window)
    size = writer.width, writer.height
    free_memory, _ = torch.cuda.mem_get_info(device)
    print(f"SparkVSR: {torch.cuda.get_device_name(device)}; VRAM available {free_memory / 2**30:.2f} of "
          f"{vram / 2**30:.2f} GiB; {width}x{height} -> {size[0]}x{size[1]}, {count} frames", flush=True)
    started = perf_counter()
    with TemporaryDirectory(prefix="pisa-", dir=Path(source).parent) as folder:
        directory = Path(folder)
        with decode_windows(*decoder_args) as windows:
            prepare_references(weights, windows, width, height, directory)
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        print("scalerina_stage=loading", flush=True)
        pipe, prompt = load_model(weights, device)
        print("scalerina_stage=processing", flush=True)
        try:
            with torch.inference_mode(), decode_windows(*decoder_args) as windows:
                for index, (raw, context) in enumerate(windows):
                    with Image.open(directory / f"{index}.png") as image:
                        pixels = np.array(image.convert("RGB"))
                    print(f"SparkVSR: restoring window {index + 1}", flush=True)
                    for frame in restore_window(raw, width, height, context, pixels, size, tile, pipe, prompt):
                        writer.write(size, frame.tobytes())
                    writer.report()
        except BaseException:
            writer.close(commit=False)
            raise
    writer.close()
    peak = torch.cuda.max_memory_reserved() / 2**30
    print(f"SparkVSR: {count / (perf_counter() - started):.2f} FPS, peak VRAM reserved {peak:.2f} GiB", flush=True)
