"""Exercise the bundled NanoVSR graph, first-run setup and video export without requiring CUDA."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

sys.path.insert(0, sys.argv[1])
import engine
import setup_backend
from workflows import CPU_DEVICE, GPU_DEVICE, METHODS, NANOVSR, Method, methods_for_device


def verify_setup(cancel):
    with (patch.object(setup_backend, "nanovsr_runtime_ready", return_value=False),
          patch.object(setup_backend, "install_nvenc") as nvenc,
          patch.object(setup_backend, "install_nvenc_onnx") as old_runtime,
          patch.object(setup_backend, "install_nanovsr_runtime") as nano_runtime):
        needs = Mock(return_value=False)
        try:
            setup_backend.provision((NANOVSR,), cancel, Mock(), approve_downloads=needs)
        except engine.Cancelled:
            assert cancel.is_set()
        else:
            raise AssertionError("Declining NanoVSR setup must cancel the export")
        needs.assert_called_once_with((("NanoVSR · TensorRT-RTX-Laufzeit", setup_backend.NANOVSR_WHEEL_SIZE),))
        nano_runtime.assert_not_called()
        cancel.clear()
        setup_backend.provision((NANOVSR,), cancel, Mock(), approve_downloads=lambda _: True)
        nano_runtime.assert_called_once()
        nvenc.assert_not_called()
        old_runtime.assert_not_called()


def verify_export(root, cancel):
    source = root / "kleiner Ausschnitt.mp4"
    engine.capture(engine.ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=24x16:rate=25:duration=0.68",
        "-f", "lavfi", "-i", "sine=frequency=740:duration=0.68",
        "-c:v", "libx264", "-c:a", "aac", source,
    ), cancel)
    popen = subprocess.Popen
    workers = []
    encoders = []

    def launch(command, *args, **kwargs):
        command = list(command)
        if len(command) > 3 and str(command[3]).endswith("nanovsr_inference.py"):
            workers.append(command)
            # Use the same frame reader, graph and writer with the CPU EP.
            # The vendor TensorRT RTX provider requires a real NVIDIA GPU.
            command = [
                *command[:3], "-c", """
from pathlib import Path
import sys
import onnxruntime as ort
worker, model, _runtime, width, height = sys.argv[1:]
sys.path.insert(0, str(Path(worker).parent))
from nanovsr_inference import session_options, upscale_frames
width, height = int(width), int(height)
options = session_options(ort, width, height)
options.intra_op_num_threads = 2
session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
print("model_ready=1", file=sys.stderr, flush=True)
upscale_frames(session, sys.stdin.buffer, sys.stdout.buffer, width, height,
               lambda count: print(f"frame={count}", file=sys.stderr, flush=True))
""", *command[3:],
            ]
        if "h264_nvenc" in command:
            encoders.append(command.copy())
            start = command.index("h264_nvenc")
            end = command.index("-b:v", start) + 2
            command[start:end] = ["libx264", "-preset", "ultrafast", "-crf", "18"]
        return popen(command, *args, **kwargs)

    results = []
    progress = Mock()
    with (patch.object(engine.subprocess, "Popen", side_effect=launch),
          patch.object(engine, "PART_FRAMES", 15)):
        engine.run_job(source, root / "export", (NANOVSR,), "4×", 0, None, cancel, progress,
                       Mock(), results.append, device=GPU_DEVICE, checkpoint=root / "checkpoints")
    result, = results
    assert result.output, result.error
    info, count = engine.probe(result.output, cancel, count=True)
    assert (info.width, info.height, info.fps_arg, count, info.audio) == (96, 64, "25/1", 17, True)
    assert len(workers) == len(encoders) == 2
    assert all(command[command.index("-cq") + 1] == "22" for command in encoders)
    assert any(call.args[4] == "TensorRT-Engine wird vorbereitet …" for call in progress.call_args_list)


def main():
    METHODS.setdefault(NANOVSR, Method("4× NanoVSR-644k", "NanoVSR-644k-x4", 4))
    assert NANOVSR in methods_for_device(GPU_DEVICE)
    assert NANOVSR not in methods_for_device(CPU_DEVICE)
    cancel = Event()
    verify_setup(cancel)
    with TemporaryDirectory(prefix="scalerina NanoVSR ") as directory:
        verify_export(Path(directory), cancel)
    print("NanoVSR graph and export verified: 17 frames split across two temporal windows, with audio.")


if __name__ == "__main__":
    main()
