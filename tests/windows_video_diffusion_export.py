"""Exercise optional video model setup and export without loading their weights."""
from contextlib import nullcontext
import json
from pathlib import Path, PureWindowsPath
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

sys.path.insert(0, sys.argv[1])
import engine
import export_control
import recavsr_inference
import recavsr_setup
import setup_backend
from video_diffusion_config import RECAVSR, SEEDVR2, SEEDVR2_Q4
from cuda_runtime import model_python, shared_python
from workflows import CPU_DEVICE, GPU_DEVICE, METHODS, Method, methods_for_device


def verify_worker_shutdown_waits_for_inherited_handles():
    calls = Mock()
    worker = calls.worker
    worker.poll.return_value = None
    python, ffmpeg = calls.python, calls.ffmpeg
    calls.process.return_value.children.return_value = [python, ffmpeg]
    with (patch.object(export_control, "os", SimpleNamespace(name="nt")),
          patch.object(export_control.psutil, "Process", calls.process),
          patch.object(export_control.psutil, "wait_procs", calls.wait_procs)):
        engine.stop_process(worker)
    calls.process.return_value.children.assert_called_once_with(recursive=True)
    assert calls.mock_calls[-5:] == [
        call.ffmpeg.kill(), call.python.kill(), call.worker.kill(), call.worker.wait(),
        call.wait_procs([ffmpeg, python], timeout=3),
    ]


def mock_installed_runtime(root, runtime):
    python = shared_python(root)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.touch()
    (python.parent / "ready").touch()
    environment = runtime / "python"
    executable = model_python(environment)
    executable.parent.mkdir(parents=True)
    executable.touch()
    (environment / "pyvenv.cfg").write_text(f"home = {python.parent}\n", encoding="utf-8")
    (environment / "ready").touch()


def verify_recavsr_setup(root, cancel):
    runtime, _, weights = setup_backend.video_model_paths(root, RECAVSR)
    mock_installed_runtime(root, runtime)
    assert not weights.exists()
    expected = sum(size for _, _, size, _ in recavsr_setup.WEIGHTS)
    progress = lambda *args: None
    calls = []

    def preflight(command, token):
        assert "check" in command and RECAVSR in command and token is cancel
        calls.append("CUDA")

    def download(url, path, digest, token, update, size):
        assert path.parent == weights and len(digest) == 64 and token is cancel
        assert url.startswith("https://huggingface.co/") and size > 0
        calls.append(path.name)

    with (patch.object(setup_backend, "APP_DIR", root),
          patch.object(setup_backend, "capture", side_effect=preflight),
          patch.object(setup_backend, "download", side_effect=download)):
        assert tuple(setup_backend.pending_downloads((RECAVSR,), ())) == (("ReCaVSR INT8 · Modellgewichte", expected),)
        setup_backend.install_video_model(RECAVSR, cancel, progress)
    assert calls == ["CUDA", *(filename for filename, *_ in recavsr_setup.WEIGHTS)]
    assert runtime.is_relative_to(root / "_internal")


def verify_recavsr_loader_paths():
    weights = PureWindowsPath(r"C:\Portable Programme\Scalerina\models\recavsr")
    loader = Mock(return_value=SimpleNamespace(precision="bf16"))
    runtime = SimpleNamespace(cuda_device_context=lambda device: nullcontext())
    modules = {
        "av": SimpleNamespace(open=lambda source: nullcontext()),
        "torch": SimpleNamespace(no_grad=nullcontext),
        "recavsr": SimpleNamespace(loader=SimpleNamespace(load=loader),
                                  session=SimpleNamespace(padded_size=lambda height, width: (height, width))),
    }
    writer = Mock(height=240, width=320)
    with (patch.dict(sys.modules, modules),
          patch.object(recavsr_inference, "load_runtime", return_value=(runtime, "cuda:0"))):
        try:
            recavsr_inference.render(weights.parent, weights, "source.mp4", 12, writer, [])
        except RuntimeError as error:
            assert str(error) == "ReCaVSR requires the INT8 ConvRot transformer."
        else:
            raise AssertionError("The mocked BF16 checkpoint must stop the render")
    loader.assert_called_once_with(str(weights / recavsr_setup.TRANSFORMER),
                                   str(weights / recavsr_setup.DECODER),
                                   str(weights / recavsr_setup.PROMPT))


def verify_recavsr_scene_reset():
    writer = Mock(height=240, width=320)
    writer.frame_count = 0
    frames = tuple(SimpleNamespace(to_ndarray=lambda *, format, n=n: n) for n in range(39))
    video = SimpleNamespace()
    container = SimpleNamespace(streams=SimpleNamespace(video=[video]), decode=lambda stream: iter(frames))
    model = SimpleNamespace(precision="int8 ConvRot", prompt=object(), latent_format=object(),
                            transformer=SimpleNamespace(model=object()), decoder=SimpleNamespace(model=object()))
    runtime = SimpleNamespace(cuda_device_context=lambda device: nullcontext())
    loader = Mock(return_value=model)
    block_schedule = Mock(side_effect=lambda length: length)
    new_stream = Mock(side_effect=lambda *args: object())
    new_decoder = Mock(side_effect=lambda *args: object())
    modules = {
        "av": SimpleNamespace(open=lambda source: nullcontext(container)),
        "torch": SimpleNamespace(no_grad=nullcontext, bfloat16=object()),
        "recavsr": SimpleNamespace(
            loader=SimpleNamespace(load=loader),
            session=SimpleNamespace(padded_size=lambda height, width: (height, width),
                                    block_schedule=block_schedule, prepare_block=object(),
                                    VideoStream=new_stream, DecoderStream=new_decoder),
        ),
    }
    shots = []
    sessions = []

    def write_shot(packets, length, size, device, prepare, stream, decoder, output):
        assert output is writer
        shots.append(tuple(next(packets) for _ in range(length)))
        sessions.append((stream, decoder))
        writer.frame_count += length

    with (patch.dict(sys.modules, modules),
          patch.object(recavsr_inference, "load_runtime", return_value=(runtime, "cuda:0")),
          patch.object(recavsr_inference, "configure_memory", return_value=None),
          patch.object(recavsr_inference, "write_blocks", side_effect=write_shot)):
        recavsr_inference.render(Path("."), Path("."), "source.mp4", 39, writer, [26, 29])
    assert shots == [tuple(range(26)), tuple(range(26, 29)), tuple(range(29, 39))]
    assert loader.call_count == 1
    assert [call.args for call in block_schedule.call_args_list] == [(26,), (3,), (10,)]
    assert len({stream for stream, _ in sessions}) == len({decoder for _, decoder in sessions}) == 3
    assert writer.frame_count == 39
    assert writer.close.call_count == 2


def main():
    verify_worker_shutdown_waits_for_inherited_handles()
    cancel = Event()
    methods = ("fastvr", RECAVSR, SEEDVR2, SEEDVR2_Q4)
    # Allow the same export smoke test to run with system FFmpeg on Linux.
    METHODS.setdefault("fastvr", Method("FastVR", "FastVR", 4))
    METHODS.setdefault(RECAVSR, Method("ReCaVSR INT8", "ReCaVSR-INT8", 4))
    METHODS.setdefault(SEEDVR2, Method("SeedVR2 3B Q8_0", "SeedVR2-3B-Q8", 4))
    METHODS.setdefault(SEEDVR2_Q4, Method("SeedVR2 3B Q4_K_M", "SeedVR2-3B-Q4", 4))
    assert set(methods) <= set(methods_for_device(GPU_DEVICE))
    assert not set(methods).intersection(methods_for_device(CPU_DEVICE))
    assert "swiftvr" not in METHODS and "swiftvr" not in setup_backend.VIDEO_MODELS
    with (TemporaryDirectory(prefix="scalerina download confirmation ") as folder,
          patch.object(setup_backend, "install_video_model") as install,
          patch.object(setup_backend, "install_nvenc") as nvenc,
          patch.object(setup_backend, "install_onnx_model") as onnx,
          patch.object(setup_backend, "APP_DIR", Path(folder))):
        approvals = []

        def approve(needs):
            approvals.append(needs)
            assert not install.called
            return False

        try:
            setup_backend.provision(("fastvr",), cancel, lambda *args: None, approve_downloads=approve)
        except engine.Cancelled:
            assert cancel.is_set()
        else:
            raise AssertionError("Declining setup must cancel the export")
        install.assert_not_called()
        assert approvals == [(("PyTorch · CUDA 13.2", None),
                              ("FastVR · Python-Pakete und Modellcode", None),
                              ("FastVR · Modellgewichte", 10_471_671_157))]
        assert not any(Path(folder).iterdir())

        cancel.clear()
        setup_backend.provision(methods, cancel, lambda *args: None, approve_downloads=lambda needs: True)
        assert [call.args[0] for call in install.call_args_list] == list(methods)
        onnx.assert_not_called()
        nvenc.assert_not_called()

        for method in ("fastvr",):
            runtime, _, weights = setup_backend.video_model_paths(Path(folder), method)
            mock_installed_runtime(Path(folder), runtime)
            for filename in setup_backend.VIDEO_MODELS[method].files:
                path = weights / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        setup_backend.provision(("fastvr",), cancel, lambda *args: None, approve_downloads=approve)
        assert len(approvals) == 1
        assert not cancel.is_set()
    with TemporaryDirectory(prefix="scalerina ReCaVSR setup ") as folder:
        verify_recavsr_setup(Path(folder), cancel)
    verify_recavsr_loader_paths()
    verify_recavsr_scene_reset()

    def pip_output(args, token, report):
        assert token is cancel
        for line in ("Downloading https://example.invalid/torch-2.10.0%2Bcu128.whl (4 MB)",
                     "Progress 2097152 of 4194304",
                     "Installing collected packages: torch"):
            report(line)

    setup_updates = []
    with patch.object(setup_backend, "run_setup_command", side_effect=pip_output):
        setup_backend.install_video_packages(
            ["pip"], "https://example.invalid", ("torch",), "FastVR", "PyTorch mit CUDA wird geladen …",
            cancel, lambda *args: setup_updates.append(args),
        )
    assert (2097152, 4194304, "FastVR · torch-2.10.0+cu128.whl · 2.1 MB / 4.2 MB geladen · 50 %") in setup_updates
    assert setup_updates[-1] == (None, None, "FastVR · Pakete werden installiert …")

    # Decimal units and boundary transitions match RestoRenate.
    for size, expected in ((0, "0 Byte"), (999, "999 Byte"), (1000, "1.0 kB"),
                           (1000000, "1.0 MB"), (1000000000, "1.0 GB")):
        assert setup_backend.format_download_size(size) == expected
    updates = []
    setup_backend.download_progress("Model", 500000000, 2000000000, lambda *args: updates.append(args))
    assert updates == [(500000000, 2000000000, "Model · 500.0 MB / 2.0 GB geladen · 25 %")]
    setup_backend.download_progress("Model", 1000000000, None, lambda *args: updates.append(args))
    assert updates[-1] == (1000000000, None, "Model · 1.0 GB geladen")


    def mock_worker(app, root, method, command, weights=None, prepped=None,
                    output=None, input_width=None, input_height=None, width=None, height=None, ffmpeg=None, fps=None, quality=None, skip_context=None, *extra):
        if command == "serve":
            assert method in (SEEDVR2, SEEDVR2_Q4)
            return [sys.executable, "-u", "-X", "utf8", "-c", """
import subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from video_diffusion_worker import StreamingVideoWriter
from worker_session import serve_requests

def render(payload):
    weights, source, output, iw, ih, width, height, ffmpeg, fps, quality, skip_context = payload["args"]
    writer = StreamingVideoWriter(Path(output) / Path(source).name, None, None,
        ffmpeg=ffmpeg, fps=fps, width=int(width), height=int(height), quality=quality, skip_context=int(skip_context))
    pixels = subprocess.check_output([ffmpeg, "-v", "error", "-i", source, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    iw, ih = int(iw), int(ih)
    frame_size = iw * ih * 3
    assert len(pixels) % frame_size == 0
    try:
        for offset in range(0, len(pixels), frame_size):
            writer.write((iw, ih), pixels[offset:offset+frame_size])
        writer.report()
    except BaseException:
        writer.close(commit=False)
        raise
    else:
        writer.close()
    return writer.frame_count

serve_requests(render)
""", str(root)]
        assert command == "render" and (width, height) == (320, 240)
        assert (input_width, input_height) == (160, 120)
        assert method in methods
        if method == RECAVSR:
            frame_count, cuts_path = extra
            cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
            if frame_count == 12:
                assert cuts == [6]
            else:
                assert all(0 < frame < frame_count for frame in cuts)
        else:
            assert extra == ()
        # Replace only GPU inference. The real worker writer still passes RGB
        # frames directly to FFmpeg and reports its actual frame count.
        return [sys.executable, "-c", """
import subprocess
import sys
from pathlib import Path
from PIL import Image
source, output, ffmpeg, fps, quality = sys.argv[1:6]
sys.path.insert(0, sys.argv[6])
from video_diffusion_worker import StreamingVideoWriter
source, output = Path(source), Path(output)
pixels = subprocess.check_output(
    [ffmpeg, '-v', 'error', '-i', str(source), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
)
writer = StreamingVideoWriter(output / source.name, 25, None, ffmpeg=ffmpeg, fps=fps,
                              width=320, height=240, quality=quality, skip_context=int(sys.argv[7]))
frame_size = 160 * 120 * 3
assert len(pixels) % frame_size == 0
try:
    for offset in range(0, len(pixels), frame_size):
        writer.append([Image.frombytes('RGB', (160, 120), pixels[offset:offset + frame_size])])
except BaseException:
    writer.close(commit=False)
    raise
else:
    writer.close()
assert not list(output.parent.rglob('*.png'))
""", str(prepped), str(output), ffmpeg,
                fps, str(quality), str(root), str(skip_context)]

    with TemporaryDirectory(prefix="scalerina video models ") as temp:
        work = Path(temp)
        source = work / "source.mp4"
        engine.capture(engine.ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest",
            "-vf", "drawbox=color=white:t=fill:enable='gte(t,0.44)'",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", source,
        ), cancel)
        results, updates = [], []
        with patch.object(engine, "video_worker_command", side_effect=mock_worker):
            engine.run_job(source, work / "output", methods, "2×", .2, .48, cancel,
                           lambda *args: updates.append(args), lambda name: None, results.append)
        assert len(results) == len(methods)
        for result in results:
            assert result.output, result.error
            video, frames = engine.probe(result.output, cancel, count=True)
            assert (video.width, video.height, video.fps_arg, video.audio, frames) == (320, 240, "25/1", True, 12)
            metadata = json.loads(engine.capture([engine.tool("ffprobe"), "-v", "error", "-of", "json",
                                                   "-show_entries", "stream=codec_type,start_time,duration",
                                                   str(result.output)], cancel))
            tracks = {track["codec_type"]: track for track in metadata["streams"]}
            for key in ("start_time", "duration"):
                assert abs(float(tracks["video"][key]) - float(tracks["audio"][key])) <= 1 / 25, tracks
        assert any(done == total == 12 for done, total, *_ in updates)
        assert not list((work / "output").glob(".scalerina-*"))

        # Exercise overlap removal on both worker routes using the real encoder.
        with (patch.object(engine, "video_worker_command", side_effect=mock_worker),
              patch.object(engine, "PART_FRAMES", 7), patch.object(engine, "CONTEXT_FRAMES", 3),
              patch.object(engine.seedvr2_setup, "PART_FRAMES", 7),
              patch.object(engine.seedvr2_setup, "CONTEXT_FRAMES", 3)):
            for method in methods:
                checked = []
                engine.run_job(source, work / "parts-output", (method,), "2×", .2, .48, cancel, lambda *event: None,
                               lambda name: None, checked.append, checkpoint=work / method)
                assert checked[0].output, checked[0].error
                assert engine.probe(checked[0].output, cancel, count=True)[1] == 12
    print("FastVR, ReCaVSR and SeedVR2 setup and streaming exports verified with simulated inference.")


if __name__ == "__main__":
    main()
