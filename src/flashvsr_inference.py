"""Run the pinned FlashVSR+ Turbo pipeline from Scalerina's export worker."""

import os
from pathlib import Path
import sys
from time import perf_counter


def main():
    # The worker sits next to PyInstaller's extensions for the GUI's Python.
    if sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
        sys.path.pop(0)

    runtime, *args = sys.argv[1:]
    runtime = Path(runtime)
    sys.path.insert(0, str(runtime))

    if args == ["--check-runtime"]:
        import torch
        import triton
        from flashvsr_attn import stream_block_sparse_attention
        from inference.output import IncrementalVideoWriter

        assert callable(stream_block_sparse_attention) and IncrementalVideoWriter is not None
        print(f"FlashVSR+ Turbo: Python {sys.version.split()[0]}, torch {torch.__version__}, Triton {triton.__version__}")
        return

    weights, source, output, width, height, ffmpeg = args
    weights = Path(weights)
    os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg

    import torch
    from inference import InferenceRequest, build_inference_pipeline
    from inference.presets import model_paths_for_mode, stream_config_for_mode

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    config = stream_config_for_mode("turbo", device=str(device), attn_kernel="triton_block_sparse",
                                    decode_every=4, tiny_decoder_mode="serial")
    paths = model_paths_for_mode(runtime, "turbo", weights / "turbo")
    paths.tiny_decoder = str(weights / "TCDecoder.ckpt")
    print("scalerina_flashvsr=loading", flush=True)
    pipeline = build_inference_pipeline(config, paths)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    print("scalerina_flashvsr=processing", flush=True)
    started = perf_counter()
    result = pipeline.infer(
        InferenceRequest(input_path=source, output_path=output, width=int(width), height=int(height)),
        progress=lambda message: print(message, flush=True),
    )
    torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) / 1024 ** 3
    print(f"Inference: {result.frames} frames, {seconds:.2f} s, {peak:.2f} GiB peak CUDA memory")


if __name__ == "__main__":
    main()
