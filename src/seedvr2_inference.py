"""Adapt the pinned standalone SeedVR2 CLI to Scalerina's RGB video writer."""
import sys
from pathlib import Path

import seedvr2_setup as config


def check_runtime(*, require_cuda=True):
    import inference_cli
    import torch
    if require_cuda and (not torch.cuda.is_available()
                         or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("SeedVR2 requires a CUDA-capable NVIDIA GPU with native BF16 support.")
    if not callable(inference_cli.process_single_file) or not callable(inference_cli.save_frames_to_video):
        raise RuntimeError("Unexpected SeedVR2 inference interface.")
    return inference_cli


def arguments(source, weights, target, width, height, dit=config.DIT):
    return [
        str(source), "--output", str(target), "--output_format", "mp4",
        "--model_dir", str(weights), "--dit_model", dit,
        "--resolution", str(min(width, height)), "--max_resolution", str(max(width, height)),
        "--batch_size", str(config.BATCH_FRAMES), "--uniform_batch_size",
        "--chunk_size", str(config.CHUNK_FRAMES), "--temporal_overlap", str(config.TEMPORAL_OVERLAP),
        "--seed", "42", "--color_correction", "lab", "--cuda_device", "0",
        "--dit_offload_device", "cpu", "--vae_offload_device", "cpu",
        "--tensor_offload_device", "cpu", "--blocks_to_swap", "24", "--swap_io_components",
        "--vae_encode_tiled", "--vae_decode_tiled", "--vae_encode_tile_size", "512",
        "--vae_decode_tile_size", "512", "--vae_encode_tile_overlap", "64",
        "--vae_decode_tile_overlap", "64", "--attention_mode", "sdpa", "--cache_dit", "--cache_vae",
    ]


def render(weights, source, output, runner_cache=None, dit=config.DIT):
    cli = check_runtime()
    import torch
    if runner_cache is None:
        runner_cache = {}
    for filename, _, size, _ in config.weights_for(dit):
        path = Path(weights) / filename
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f"Missing or incomplete SeedVR2 weight: {filename}")

    # The pinned upstream CLI delivers RGB tensors in THWC layout. Keep
    # Scalerina's H.264 writer and skip context only there, not twice.
    class Sink:
        def release(self):
            pass

    sink = Sink()
    target = output.target

    def save_frames(frames_tensor, output_path, fps=30.0, writer=None,
                    video_backend="opencv", use_10bit=False):
        if Path(output_path) != target or writer not in (None, sink):
            raise RuntimeError("Unexpected SeedVR2 output path or writer.")
        for frame in frames_tensor:
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise RuntimeError("SeedVR2 returned a non-RGB frame.")
            rgb = frame.detach().cpu().float().clamp(0, 1).mul(255).round().to(torch.uint8).contiguous()
            output.write((int(rgb.shape[1]), int(rgb.shape[0])), rgb.numpy().tobytes())
        output.report()
        return sink

    original_argv, original_save = sys.argv, cli.save_frames_to_video
    try:
        sys.argv = ["inference_cli.py", *arguments(source, weights, target, output.width, output.height, dit)]
        args = cli.parse_arguments()
        cli.save_frames_to_video = save_frames
        print("\nscalerina_stage=processing", flush=True)
        count = cli.process_single_file(str(source), args, ["0"], str(target), runner_cache=runner_cache)
        if count <= 0 or count != output.frame_count:
            raise RuntimeError("SeedVR2 did not return the expected frame sequence.")
    except BaseException:
        output.close(commit=False)
        raise
    else:
        output.close()
    finally:
        sys.argv = original_argv
        cli.save_frames_to_video = original_save
