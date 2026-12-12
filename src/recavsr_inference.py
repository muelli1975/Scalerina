"""Run the pinned ReCaVSR inference core inside Scalerina's video worker."""
from itertools import islice, pairwise
import logging
import os
import sys
from time import perf_counter

import recavsr_setup


def load_runtime(source):
    os.environ.setdefault("TRITON_CACHE_DIR", str(source.parent / "triton-cache"))
    import comfy_aimdo.control as aimdo

    dynamic = aimdo.init(implementation="cuda", nvml_pressure=True)
    import torch

    if (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
            or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("ReCaVSR INT8 requires an NVIDIA GPU with CUDA and native BF16 (RTX 30 series or newer).")

    import comfy.memory_management
    import comfy.model_management as memory
    import comfy.model_patcher
    import comfy_kitchen
    from comfy.cli_args import args
    from recavsr import attention

    cuda = comfy_kitchen.list_backends().get("cuda", {})
    kernels = {"int8_linear", "window_attention"}
    if attention.triton is None or cuda.get("disabled") or not kernels.issubset(cuda.get("capabilities", ())):
        raise RuntimeError("ReCaVSR INT8 requires the native CUDA INT8 and Triton kernels.")
    device = memory.get_torch_device()
    if dynamic and aimdo.init_devices(((device.index, int(args.vram_headroom * 2**30)),)):
        comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
        comfy.memory_management.aimdo_enabled = True
        logging.info("ReCaVSR INT8: dynamic VRAM enabled on %s", device)
    else:
        logging.warning("ReCaVSR INT8: dynamic VRAM unavailable, using the standard Comfy memory manager.")
    return memory, device


def check_runtime(source):
    logging.basicConfig(level=logging.INFO)
    _, device = load_runtime(source)
    import torch
    import comfy_kitchen
    from recavsr import attention, flashdecoder, loader, session

    if not all(map(callable, (loader.load, session.VideoStream, session.DecoderStream))):
        raise RuntimeError("The ReCaVSR loader or streaming session is unavailable.")

    # Run the actual three GPU kernels before downloading the checkpoints.
    with torch.no_grad():
        x = torch.ones((16, 256), dtype=torch.bfloat16, device=device)
        weight = torch.ones((256, 256), dtype=torch.int8, device=device)
        scale = torch.ones(256, dtype=torch.float32, device=device)
        with comfy_kitchen.use_backend("cuda"):
            linear = comfy_kitchen.int8_linear(x, weight, scale, convrot=True)
        q = torch.ones((1, 4, 1, 128), dtype=torch.bfloat16, device=device)
        index = torch.zeros(1, dtype=torch.int32, device=device)
        cos = torch.ones((1, 22), device=device)
        local = attention.windowed_attention(q, q, q, q, q, index - 1, index, index,
                                             cos, torch.zeros_like(cos), 2, 2, 2, 2, "fast")
        pixel = torch.ones((1, 1, 4, 64), dtype=torch.bfloat16, device=device)
        with comfy_kitchen.use_backend("cuda"):
            decoded = flashdecoder.local_attention(pixel, pixel, pixel, 2, 2, (2, 2), 1, 1, "fast")
        if not all(torch.isfinite(output).all().item() for output in (linear, local, decoded)):
            raise RuntimeError("ReCaVSR kernel self-test returned non-finite values.")


def configure_memory(memory, model, height, width, device):
    # The upstream preview budgets by 32px tokens. Allow the same input
    # projection chunking and cache offload while preserving output geometry.
    tokens = (height // 32) * (width // 32)
    need = tokens * int(2.6 * 2**20)
    budget = memory.get_total_memory(device) * 0.85
    chunk = 0
    if need > budget:
        chunk = 4
        need -= tokens * int(0.66 * 2**20)
    cache_device = None
    if need > budget:
        cache_device = "cpu"
        need -= tokens * 66 * 2 * 3072 * 2
    if need > budget:
        raise RuntimeError(f"ReCaVSR needs about {need / 2**30:.1f} GiB of VRAM for {width}x{height}; "
                           "choose a smaller target size.")
    model.transformer.model.lq_proj.chunk = chunk
    memory.load_models_gpu(model.patchers(), memory_required=need)
    return cache_device


def write_blocks(packets, blocks, size, device, prepare_block, stream, decoder, writer):
    import numpy
    import torch

    height, width = size
    for _, valid, padded in blocks:
        block = list(islice(packets, valid))
        if len(block) != valid:
            raise RuntimeError("ReCaVSR received fewer video frames than expected.")
        lq = prepare_block(numpy.stack(block), 0, valid, padded, size, device)
        latent = stream.step(lq)
        remaining = valid
        for rgb in decoder.step(latent, lq):
            take = min(remaining, rgb.shape[2])
            if take:
                frame = rgb[0, :, :take, :height, :width].transpose(0, 1)
                pixels = (frame.float().clamp(-1, 1) * 0.5 + 0.5).mul_(255).round_()
                pixels = pixels.to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
                for frame in pixels:
                    writer.write((width, height), frame.tobytes())
                remaining -= take
        if remaining:
            raise RuntimeError("The ReCaVSR FlashDecoder did not produce all frames in a block.")
        writer.report()


def load_model(source_root, weights):
    logging.basicConfig(level=logging.INFO)
    memory, device = load_runtime(source_root)
    import torch
    from recavsr import loader

    with torch.no_grad(), memory.cuda_device_context(device):
        model = loader.load(str(weights / recavsr_setup.TRANSFORMER),
                            str(weights / recavsr_setup.DECODER),
                            str(weights / recavsr_setup.PROMPT))
        if model.precision != "int8 ConvRot":
            raise RuntimeError("ReCaVSR requires the INT8 ConvRot transformer.")
    return memory, device, model


def render(source_root, weights, source, count, writer, cuts, *, get_model=load_model):
    try:
        memory, device, model = get_model(source_root, weights)
        import av
        import torch
        from recavsr import session

        target_size = writer.height, writer.width
        height, width = session.padded_size(*target_size)
        with torch.no_grad(), memory.cuda_device_context(device), av.open(str(source)) as container:
            cache = configure_memory(memory, model, height, width, device)
            cache_device = torch.device(cache) if cache else None
            input_stream = container.streams.video[0]
            input_stream.thread_type = "AUTO"
            frames = (frame.to_ndarray(format="rgb24") for frame in container.decode(input_stream))
            print("\nscalerina_stage=processing", flush=True)
            start = perf_counter()
            for first, end in pairwise((0, *cuts, count)):
                stream = session.VideoStream(model.transformer.model, model.prompt, height, width, 42, device,
                                             "fast", cache_device)
                decoder = session.DecoderStream(model.decoder.model, model.latent_format, device, torch.bfloat16, "fast")
                # Each shot gets its own schedule. Its last block pads with that shot's last frame.
                write_blocks(frames, session.block_schedule(end - first), target_size, device, session.prepare_block,
                             stream, decoder, writer)
                del stream, decoder
            if writer.frame_count != count or next(frames, None) is not None:
                raise RuntimeError("The ReCaVSR input and output frame counts do not match.")
            writer.close()
            elapsed = perf_counter() - start
            logging.info("ReCaVSR INT8: %d frames, %d scene resets, %.2f FPS including encoding; attention cache on %s.",
                         count, len(cuts), count / elapsed, cache or device)
    finally:
        writer.close(commit=False)
