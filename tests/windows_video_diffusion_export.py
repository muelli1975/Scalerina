"""Exercise optional video model setup and export without loading their weights."""
from contextlib import nullcontext
from email.message import Message
from hashlib import sha256
from io import BytesIO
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
from video_diffusion_config import RECAVSR
from cuda_runtime import model_python, shared_python
from workflows import CPU_DEVICE, GPU_DEVICE, METHODS, Method, methods_for_device


def verify_model_download_resume():
    payload = b"v" * (1024 * 1024) + b"tail"
    cancel = Event()
    offsets = []

    def respond(request, *, timeout):
        offset = 1024 * 1024 if offsets else 0
        assert request.get_header("Range") == (f"bytes={offset}-" if offset else None)
        offsets.append(offset)
        response = BytesIO(payload[offset:])
        response.getcode = lambda: 206 if offset else 200
        response.headers = Message()
        response.headers["Content-Type"] = "application/octet-stream"
        response.headers["Content-Length"] = str(len(payload) - offset)
        if offset:
            response.headers["Content-Range"] = f"bytes {offset}-{len(payload)-1}/{len(payload)}"
        return response

    def stop_after_block(written, total, message):
        if written == 1024 * 1024:
            cancel.set()

    with TemporaryDirectory() as directory, patch.object(setup_backend, "open_download", side_effect=respond):
        path = Path(directory) / "model.bin"
        file = setup_backend.ModelFile("https://example.invalid/model", path, sha256(payload).hexdigest(), len(payload))
        try:
            file.fetch(cancel, stop_after_block)
        except engine.Cancelled:
            pass
        else:
            raise AssertionError("Cancellation must interrupt the transfer")
        assert not path.exists()
        assert path.with_suffix(".bin.download").stat().st_size == 1024 * 1024
        cancel.clear()
        file.fetch(cancel, lambda *_: None)
        assert offsets == [0, 1024 * 1024] and path.read_bytes() == payload
        assert file.ready(cancel, lambda *_: None)
        assert not path.with_suffix(".bin.download").exists()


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
        plan = setup_backend.setup_plan((RECAVSR,), GPU_DEVICE, cancel, progress)
        assert sum(plan.downloads.values()) == expected
        setup_backend.install_video_model(RECAVSR, plan.files[RECAVSR], cancel, progress)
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
    verify_model_download_resume()
    cancel = Event()
    methods = ("fastvr", RECAVSR)
    # Allow the same export smoke test to run with system FFmpeg on Linux.
    METHODS.setdefault("fastvr", Method("FastVR", "FastVR", 4))
    METHODS.setdefault(RECAVSR, Method("ReCaVSR INT8", "ReCaVSR-INT8", 4))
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
                              *((f"FastVR · {name}", size) for name, size, _ in setup_backend.FASTVR_FILES))]
        assert not any(Path(folder).iterdir())

        cancel.clear()
        with patch.object(setup_backend.ModelFile, "fetch", autospec=True) as fetch:
            setup_backend.provision(methods, cancel, lambda *args: None, approve_downloads=lambda needs: True)
            assert fetch.call_count == len(setup_backend.FASTVR_FILES) + len(recavsr_setup.WEIGHTS)
        assert [call.args[0] for call in install.call_args_list] == list(methods)
        onnx.assert_not_called()
        nvenc.assert_not_called()

        runtime, _, weights = setup_backend.video_model_paths(Path(folder), "fastvr")
        mock_installed_runtime(Path(folder), runtime)
        weights.mkdir(parents=True)
        filename = "tiny.safetensors"
        (weights / filename).write_bytes(b"tiny")
        with patch.object(setup_backend, "FASTVR_FILES", ((filename, 4, sha256(b"tiny").hexdigest()),)):
            setup_backend.provision(("fastvr",), cancel, lambda *args: None, approve_downloads=approve)
            (weights / filename).write_bytes(b"fake")
            plan = setup_backend.setup_plan(("fastvr",), GPU_DEVICE, cancel, lambda *_: None)
            assert plan.downloads == {f"FastVR · {filename}": 4}
            (weights / (filename + ".download")).write_bytes(b"ti")
            partial = setup_backend.setup_plan(("fastvr",), GPU_DEVICE, cancel, lambda *_: None)
            assert partial.downloads == {f"FastVR · {filename}": 2}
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


    def mock_worker(app, root, method, command, weights):
        assert command == "serve" and method in methods
        # Replace only GPU inference. The real worker writer still passes RGB
        # frames directly to FFmpeg and reports its actual frame count.
        return [sys.executable, "-c", """
import subprocess
import sys
from pathlib import Path
from PIL import Image
import json
sys.path.insert(0, sys.argv[1])
from video_diffusion_worker import StreamingVideoWriter
from worker_session import serve_requests

def render(payload):
    source, output, input_width, input_height, width, height, ffmpeg, fps, quality, skip, *extra = payload
    assert (int(input_width), int(input_height), int(width), int(height)) == (160, 120, 320, 240)
    if sys.argv[2] == "recavsr":
        count, path = extra
        cuts = json.loads(Path(path).read_text(encoding="utf-8"))
        assert cuts == [6] if int(count) == 12 else all(0 < n < int(count) for n in cuts)
    else:
        assert not extra
    source, output = Path(source), Path(output)
    pixels = subprocess.check_output(
        [ffmpeg, '-v', 'error', '-i', str(source), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    )
    writer = StreamingVideoWriter(output / source.name, 25, None, ffmpeg=ffmpeg, fps=fps,
                                  width=320, height=240, quality=quality, skip_context=int(skip))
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
    return writer.frame_count

serve_requests(render)
""", str(root), method]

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
              patch.object(engine, "PART_FRAMES", 7), patch.object(engine, "CONTEXT_FRAMES", 3)):
            for method in methods:
                checked = []
                engine.run_job(source, work / "parts-output", (method,), "2×", .2, .48, cancel, lambda *event: None,
                               lambda name: None, checked.append, checkpoint=work / method)
                assert checked[0].output, checked[0].error
                assert engine.probe(checked[0].output, cancel, count=True)[1] == 12
        # Close during the first section, then restart in a fresh worker.
        for method in methods:
            token = export_control.ExportControl(lambda event: token.save_and_close() if event == "paused" else None)
            def progress(_done, _total, _label, _eta, stage):
                if stage == "CUDA wird gestartet …":
                    token.pause()
            parts = work / ("early-" + method)
            checked = []
            with patch.object(engine, "video_worker_command", side_effect=mock_worker):
                try:
                    engine.run_job(source, work / "early-output", (method,), "2×", .2, .48, token,
                                   progress, lambda name: None, checked.append, checkpoint=parts)
                except engine.Cancelled:
                    pass
                else:
                    raise AssertionError("Expected a saved prefix before closing")
                records = json.loads((parts / "parts.json").read_text())["parts"]
                assert [r["frames"] for r in records] == [1], records
                engine.run_job(source, work / "early-output", (method,), "2×", .2, .48, Event(),
                               lambda *args: None, lambda name: None, checked.append, checkpoint=parts)
            assert len(checked) == 1 and checked[0].output, checked
            info, frames = engine.probe(checked[0].output, Event(), count=True)
            assert frames == 12 and info.audio and info.fps_arg == "25/1"
    print("FastVR and ReCaVSR setup and streaming exports verified with simulated inference.")


if __name__ == "__main__":
    main()
