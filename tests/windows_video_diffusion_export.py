"""Exercise both video-model export routes without loading their weights."""
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, sys.argv[1])
import engine
import setup_backend
from video_diffusion_worker import swiftvr
from workflows import CPU_DEVICE, GPU_DEVICE, METHODS, Method, methods_for_device


def check_swiftvr_frame_batches():
    class Tensor(tuple):
        pass

    reader = MagicMock()
    reader.__len__.return_value = 5
    device = SimpleNamespace(is_tensor=lambda batch: isinstance(batch, Tensor),
                             from_numpy=Mock(side_effect=Tensor), inference_mode=nullcontext)
    session = SimpleNamespace(step=Mock(return_value=(1, 2, 3, 4)), flush=lambda: None)

    def save_frame(path, *, compress_level):
        path.touch()

    modules = {
        "decord": SimpleNamespace(VideoReader=lambda source: reader),
        "torch": device,
        "PIL": SimpleNamespace(Image=SimpleNamespace(fromarray=lambda frame: SimpleNamespace(save=save_frame))),
        "swiftvr": SimpleNamespace(SwiftVRPipeline=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: SimpleNamespace(stream=lambda **kwargs: session)
        )),
        "swiftvr.io": SimpleNamespace(ntchw_to_uint8_frames=lambda chunk: chunk),
    }
    with TemporaryDirectory(prefix="scalerina swiftvr frames ") as folder, patch.dict(sys.modules, modules):
        for bridge in ("torch", "native"):
            if bridge == "torch":
                reader.get_batch.side_effect = Tensor
            else:
                reader.get_batch.side_effect = lambda indexes: SimpleNamespace(asnumpy=lambda: indexes)
            output = Path(folder) / bridge
            session.step.reset_mock()
            device.from_numpy.reset_mock()
            swiftvr("input.mp4", "weights", output, 320, 240)
            batches = [call.args[0] for call in session.step.call_args_list]
            assert all(isinstance(batch, Tensor) for batch in batches)
            assert batches == [(0, 1, 2, 3), (4, 4, 4, 4)]
            assert device.from_numpy.call_count == (0 if bridge == "torch" else 2)
            assert sorted(path.name for path in output.iterdir()) == [
                f"{frame:06d}.png" for frame in range(1, 6)
            ]


def main():
    check_swiftvr_frame_batches()
    cancel = Event()
    methods = ("fastvr", "swiftvr")
    # Allow the same export smoke test to run with system FFmpeg on Linux.
    for name in methods:
        METHODS.setdefault(name, Method(name, name, 4))
    assert set(methods) <= set(methods_for_device(GPU_DEVICE))
    assert not set(methods).intersection(methods_for_device(CPU_DEVICE))
    with (TemporaryDirectory(prefix="scalerina download confirmation ") as folder,
          patch.object(setup_backend, "install_video_model") as install,
          patch.object(setup_backend, "install_nvenc") as nvenc,
          patch.object(setup_backend, "APP_DIR", Path(folder))):
        approvals = []

        def approve(needs):
            approvals.append(needs)
            assert not install.called
            return False

        try:
            setup_backend.provision(methods, cancel, lambda *args: None, approve_downloads=approve)
        except engine.Cancelled:
            assert cancel.is_set()
        else:
            raise AssertionError("Declining setup must cancel the export")
        install.assert_not_called()
        assert len(approvals) == 1 and len(approvals[0]) == 4
        assert not any(Path(folder).iterdir())

        cancel.clear()
        setup_backend.provision(methods, cancel, lambda *args: None, approve_downloads=lambda needs: True)
        assert [call.args[0] for call in install.call_args_list] == list(methods)
        nvenc.assert_not_called()

        for method in methods:
            runtime, _, weights = setup_backend.video_model_paths(Path(folder), method)
            runtime.mkdir(parents=True)
            (runtime / "ready").touch()
            for filename in setup_backend.VIDEO_MODELS[method].files:
                path = weights / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        setup_backend.provision(methods, cancel, lambda *args: None, approve_downloads=approve)
        assert len(approvals) == 1
        assert not cancel.is_set()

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
    assert (2097152, 4194304, "FastVR · torch-2.10.0+cu128.whl · 2,0 / 4,0 MiB geladen · 50 %") in setup_updates
    assert setup_updates[-1] == (None, None, "FastVR · Pakete werden installiert …")

    def mock_worker(app, root, method, command, weights, prepped,
                    output, input_height, width, height, ffmpeg):
        assert command == "render" and (width, height) == (320, 240)
        if method == "fastvr":
            output = output.parent / "render_frames" / "input"
        output.mkdir(parents=True)
        return engine.ffmpeg("-i", prepped, "-start_number", 1, output / "%06d.png")

    with TemporaryDirectory(prefix="scalerina video models ") as temp:
        work = Path(temp)
        source = work / "source.mp4"
        engine.capture(engine.ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", source,
        ), cancel)
        results, updates = [], []
        with patch.object(engine, "video_worker_command", side_effect=mock_worker):
            engine.run_job(source, work / "output", methods, "2×", .2, .48, cancel,
                           lambda *args: updates.append(args), lambda name: None, results.append)
        assert len(results) == 2
        for result in results:
            assert result.output, result.error
            video, frames = engine.probe(result.output, cancel, count=True)
            assert (video.width, video.height, video.fps_arg, video.audio, frames) == (320, 240, "25/1", True, 12)
        assert any(done == total == 12 for done, total, *_ in updates)
        assert not list((work / "output").glob(".scalerina-*"))


if __name__ == "__main__":
    main()
