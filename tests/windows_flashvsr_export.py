"""Check the FlashVSR export routing on a Windows runner without a GPU."""

from pathlib import Path
from itertools import groupby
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
    manifest = setup_backend.flashvsr_weight_manifest()
    assert not FLASHVSR_RUNTIME.exists(), "A fresh Windows package must defer CUDA setup"
    with (patch.object(setup_backend, "install_flashvsr_runtime") as install_runtime,
          patch.object(setup_backend, "capture", return_value=b"ready\n"),
          patch.object(setup_backend, "download") as download,
          patch.object(setup_backend, "install_nvenc") as nvenc,
          patch.object(setup_backend, "install_nvenc_onnx") as tensorrt):
        approvals = []
        try:
            setup_backend.provision((key,), cancel, progress, device=GPU_DEVICE,
                                    approve_downloads=lambda _needs: False)
        except engine.Cancelled:
            assert cancel.is_set()
        else:
            raise AssertionError("Declining Turbo setup must cancel the export")
        install_runtime.assert_not_called()
        download.assert_not_called()
        cancel.clear()
        setup_backend.provision((key,), cancel, progress, device=GPU_DEVICE,
                                approve_downloads=lambda needs: approvals.append(needs) or True)
        install_runtime.assert_called_once_with(cancel, progress)
        assert approvals == [(("PyTorch · CUDA 13.2", None),
                              ("FlashVSR+ Turbo · Python-Pakete und Modellcode", None),
                              *((f"FlashVSR+ Turbo · {Path(item['path']).name}", item["size"]) for item in manifest["files"]))]
        assert download.call_count == 3
        for call, item in zip(download.call_args_list, manifest["files"]):
            url, path, digest, token, callback, size = call.args
            assert url.endswith("/" + manifest["revision"] + "/" + item["path"])
            assert path == engine.MODELS / "flashvsr-plus" / item["path"]
            assert (digest, size) == (item["sha256"], item["size"])
            assert token is cancel and callback is progress
        nvenc.assert_not_called()
        tensorrt.assert_not_called()

    run_process = engine.run_logged_process

    def simulate_inference(args, token, log, on_line, **kwargs):
        if log.name != "flashvsr.log":
            return run_process(args, token, log, on_line, **kwargs)
        prepared, rendered, width, height, _ffmpeg = args[-5:]
        video, actual_frames = engine.probe(prepared, token, count=True)
        assert (video.width, video.height) == (int(width), int(height)) == (640, 512)
        assert actual_frames in (7, 8, 12)
        on_line(b"scalerina_flashvsr=loading")
        on_line(b"scalerina_flashvsr=processing")
        shutil.copyfile(prepared, rendered)
        on_line(f"Decode segment 1/1 · 3 latent · {actual_frames} output frames".encode("utf-8"))
        on_line(b"TinyDecoder complete")
        return b"TinyDecoder complete"

    with TemporaryDirectory(prefix="flashvsr CI ") as folder:
        folder = Path(folder)
        source = folder / "source.mp4"
        engine.capture(engine.ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24000/1001:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", source
        ), cancel)
        results, updates = [], []
        with patch.object(engine, "run_logged_process", side_effect=simulate_inference):
            engine.run_job(source, folder / "output", (key,), "4×", .083, .5, cancel,
                           lambda *event: updates.append(event), lambda method: None, results.append)
        assert any(done == 12 and "Ausschnitt wird vorbereitet" in label for done, _, label, *_ in updates)
        assert any(done == 12 and total == 12 and "MP4 wird kodiert" in label
                   for done, total, label, *_ in updates)
        assert any(done == total == 12 and label == "FlashVSR+ Turbo (CUDA) · 12 / 12 Frames · Video wird berechnet …"
                   for done, total, label, *_ in updates)
        assert [stage for stage, _ in groupby(update[4].split(" · ")[0] for update in updates)] == [
            "Ausschnitt wird vorbereitet …",
            "Vorbereiteter Ausschnitt wird geprüft …",
            "CUDA wird gestartet …",
            "Modell wird geladen …",
            "Video wird berechnet …",
            "Zwischenvideo wird abgeschlossen …",
            "Zwischenvideo wird geprüft …",
            "MP4 wird kodiert …",
            "Tonspur wird hinzugefügt …",
            "MP4-Index wird geschrieben …",
            "Ausgabedatei wird geprüft …",
            "Zwischendateien werden entfernt …",
            "Ausgabedatei wird abgelegt …",
        ]
        assert len(results) == 1 and results[0].output, results
        video, count = engine.probe(results[0].output, cancel, count=True)
        assert (video.width, video.height, count) == (640, 480, 12)
        assert video.audio and video.fps_arg == "24000/1001", video
        assert "FlashVSR-Plus-Turbo" in results[0].output.name
        with (patch.object(engine, "run_logged_process", side_effect=simulate_inference),
              patch.object(engine, "PART_FRAMES", 7), patch.object(engine, "CONTEXT_FRAMES", 3)):
            checked = []
            updates = []
            engine.run_job(source, folder / "parts-output", (key,), "4×", .083, .5, cancel,
                           lambda *event: updates.append(event), lambda method: None, checked.append,
                           checkpoint=folder / "parts")
            assert checked[0].output, checked[0].error
            assert engine.probe(checked[0].output, cancel, count=True)[1] == 12
            assert all("Abschnitt" not in label for _, _, label, *_ in updates)
            assert any(done == 7 and "7 / 12 Frames" in label and "FPS" in label
                       for done, _, label, *_ in updates)
            assert all(done == 0 for done, _, _, _, stage in updates if stage == "Ausschnitt wird vorbereitet …")
    print("FlashVSR+ first-run provisioning and export routing verified: 640x480, 12 frames, NTSC rate and audio.")


if __name__ == "__main__":
    main()
