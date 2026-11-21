"""Check the FlashVSR export routing on a Windows runner without a GPU."""

import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
import engine
import setup_backend
from workflows import CPU_DEVICE, FLASHVSR_RUNTIME, FLASHVSR_TURBO, GPU_DEVICE, methods_for_device


def main():
    cancel = Event()
    progress = lambda *args: None
    key = FLASHVSR_TURBO
    assert key in methods_for_device(GPU_DEVICE) and key not in methods_for_device(CPU_DEVICE)
    manifest = json.loads((FLASHVSR_RUNTIME / "weights.json").read_text(encoding="utf-8"))
    with (patch.object(setup_backend, "capture", return_value=b"ready\n"),
          patch.object(setup_backend, "download") as download,
          patch.object(setup_backend, "install_nvenc") as nvenc,
          patch.object(setup_backend, "install_nvenc_onnx") as tensorrt):
        setup_backend.provision((key,), cancel, progress, device=GPU_DEVICE)
        assert download.call_count == 3
        for call, item in zip(download.call_args_list, manifest["files"]):
            url, path, digest, token, callback, size = call.args
            assert url.endswith("/" + manifest["revision"] + "/" + item["path"])
            assert path == engine.MODELS / "flashvsr-plus" / item["path"]
            assert (digest, size) == (item["sha256"], item["size"])
            assert token is cancel and callback is progress
        nvenc.assert_not_called()
        tensorrt.assert_not_called()

    def copy_aligned_input(prepared, rendered, padded_size, work, token, update):
        video, frames = engine.probe(prepared, token, count=True)
        assert (video.width, video.height) == padded_size == (640, 512)
        assert frames == 12
        shutil.copyfile(prepared, rendered)

    with TemporaryDirectory(prefix="flashvsr CI ") as folder:
        folder = Path(folder)
        source = folder / "source.mp4"
        engine.capture(engine.ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24000/1001:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", source
        ), cancel)
        results = []
        with patch.object(engine, "render_flashvsr_turbo", side_effect=copy_aligned_input) as render:
            engine.run_job(source, folder / "output", (key,), "4×", .083, .5, cancel, progress,
                           lambda method: None, results.append)
        render.assert_called_once()
        assert len(results) == 1 and results[0].output, results
        video, count = engine.probe(results[0].output, cancel, count=True)
        assert (video.width, video.height, count) == (640, 480, 12)
        assert video.audio and video.fps_arg == "24000/1001", video
        assert "FlashVSR-Plus-Turbo" in results[0].output.name
    print("FlashVSR+ first-run provisioning and export routing verified: 640x480, 12 frames, NTSC rate and audio.")


if __name__ == "__main__":
    main()
