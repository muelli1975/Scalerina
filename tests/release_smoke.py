"""Exercise folder export, VFR timing and optional finish actions in the extracted app."""
from errno import ENOTSUP
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tkinter as tk
from threading import Event
from tempfile import TemporaryDirectory
from unittest.mock import patch

application = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(application / "_internal"))
import app as gui
from completion import CLOSE, NOTHING, SHUTDOWN
from engine import Cancelled, commit_result, probe, tool
from setup_backend import ONNX_TWO_PASS_WEIGHTS, ONNX_WEIGHTS
from workflows import CPU_DEVICE, LANCZOS

models = application / "models" / "onnx"
expected = {weight.path for weights in (ONNX_WEIGHTS, ONNX_TWO_PASS_WEIGHTS) for weight in weights.values()}
assert {path.name for path in models.glob("*.onnx")} == expected
assert (application / "licenses" / "LiveActionV1-SPAN-Model.txt").is_file()
for name in ("tools", "bundled_models", "licenses"):
    assert not (application / "_internal" / name).exists(), name
for name in ("ffmpeg", "ffprobe"):
    assert Path(tool(name)).parent == application / "tools", tool(name)
model_times = {path: path.stat().st_mtime_ns for path in models.glob("*.onnx")}


def wait(root, condition):
    deadline = time.monotonic() + 180
    while not condition():
        root.update()
        assert time.monotonic() < deadline, "Timed out waiting for the exported app"
        time.sleep(0.02)


def ffmpeg(*args):
    return subprocess.check_output([tool("ffmpeg"), "-nostdin", "-v", "error", "-y", *map(str, args)])


def fixtures(source):
    ffmpeg("-f", "lavfi", "-i", "color=black:size=64x64:rate=10:duration=3",
           "-f", "lavfi", "-i",
           "aevalsrc=0.8*sin(2*PI*1000*t)*(between(t\\,0.47\\,0.62)+between(t\\,1.97\\,2.2)):s=16000:d=3",
           "-vf", "drawbox=c=white:t=fill:enable='between(t,0.47,0.62)+between(t,1.97,2.2)',"
           "select='lt(n,15)+not(mod(n,2))'",
           "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
           source / "A variable.mp4")
    (source / "B corrupt.mp4").write_bytes(b"this is not a video\n")
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x64:r=6:d=1", "-c:v", "libx264", source / "C normal.mp4")
    (source / "note.txt").write_text("ignored", encoding="utf-8")
    nested = source / "nested"
    nested.mkdir()
    shutil.copyfile(source / "C normal.mp4", nested / "ignored.mp4")


def verify_av(path):
    import numpy as np
    fps = float(probe(path, Event()).fps)
    pixels = ffmpeg("-i", path, "-an", "-vf", "scale=2:2,format=gray", "-f", "rawvideo", "-")
    frames = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, 4).mean(axis=1)
    audio = ffmpeg("-i", path, "-vn", "-ac", 1, "-ar", 16000, "-f", "s16le", "-")
    samples = np.frombuffer(audio, dtype="<i2").astype(float)
    for beat in (0.5, 2.0):
        lit = [i / fps for i, value in enumerate(frames) if value > 180 and abs(i / fps - beat) < 0.25]
        start, end = (round((beat + offset) * 16000) for offset in (-0.25, 0.25))
        sound = np.flatnonzero(np.abs(samples[start:end]) > 4000)
        assert lit and sound.size, (lit, sound.size)
        assert abs(lit[0] - (start + sound[0]) / 16000) <= 1 / fps + 0.025
    assert abs(len(samples) / 16000 - len(frames) / fps) <= 1 / fps + 0.05


with TemporaryDirectory(prefix="scalerina-release-smoke-") as temp:
    folder = Path(temp).resolve()
    source = folder / "Mixed videos"
    source.mkdir()
    fixtures(source)
    constant = folder / "Constant with B-frames.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x64:r=30000/1001", "-frames:v", 200,
           "-c:v", "libx264", "-bf", 6, constant)
    timing = probe(constant, Event(), check_timing=True)
    assert not timing.variable_fps and timing.native_frames == 200, timing
    assert probe(source / "A variable.mp4", Event(), check_timing=True).variable_fps
    assert not probe(source / "C normal.mp4", Event(), check_timing=True).variable_fps

    if sys.platform != "win32":
        target = folder / "fallback"
        target.mkdir()
        (target / "Test_01_LiveActionV1-SPAN-x2_128p.mp4").write_bytes(b"keep")
        payload = folder / "payload"
        payload.write_bytes(b"complete data")
        with patch("engine.os.link", side_effect=OSError(ENOTSUP, "hard links unavailable")):
            result = commit_result(payload, target, "Test", "liveaction", 128)
        assert result.read_bytes() == b"complete data"
        assert (target / "Test_01_LiveActionV1-SPAN-x2_128p.mp4").read_bytes() == b"keep"
        assert not list(target.glob("*.lock"))

    with patch.object(gui, "SETTINGS", folder / "settings.json"):
        root = tk.Tk()
        root.withdraw()
        try:
            app = gui.App(root)
            root.deiconify()
            assert app.methods() == ("liveaction",)
            root.update()
            info = app.source_info_label
            one_line = info.winfo_reqheight()
            description = ("7680 × 4320 · Ausschnitt 6160 × 3890 · 29.970 fps · 00:47:58"
                           " · HDR · Variable Bildrate → Export mit konstanter Bildrate")
            app.info.set(description)
            root.update()
            assert app.info.get() == description
            assert info.winfo_height() >= info.winfo_reqheight() > one_line
            app.info.set("")
            app.device.set(CPU_DEVICE)
            app.height.set("2×")
            app.source.set(str(source))
            app.full.set(False)
            app.cut_state()
            assert str(app.length_entry.cget("state")) == "disabled"
            app.completion.choice.set(SHUTDOWN)
            with patch("completion.request_shutdown") as shutdown:
                app.start_export()
                wait(root, lambda: not app.busy)
                assert app.completion.choice.get() == NOTHING and app.completion.dialog is None
                shutdown.assert_not_called()
            items = list(app.result_details.values())
            assert len(items) == 3 and [item.output is not None for item in items] == [True, False, True], items
            assert items[0].output.parent == source / "output"
            assert list((source / "output").glob(".scalerina-*")) == []
            verify_av(items[0].output)

            assert list(app.method_menu.choices)[-1] == LANCZOS
            app.method.set(LANCZOS)
            app.source.set(str(source / "A variable.mp4"))
            app.full.set(True)
            app.output.set(str(folder / "Lanczos"))
            app.method_changed()
            assert app.method_display.get() == "Lanczos"
            app.start_export()
            wait(root, lambda: not app.busy)
            item, = app.result_details.values()
            assert item.output and "Lanczos" in item.output.name, item
            verify_av(item.output)
            app.method.set("liveaction")
            app.method_changed()

            app.completion.choice.set(CLOSE)
            with patch("app.inspect_export", side_effect=Cancelled):
                app.start_export()
                wait(root, lambda: not app.busy)
                assert not app.closing and app.completion.choice.get() == NOTHING

            with patch("completion.request_shutdown") as shutdown:
                app.completion.choice.set(SHUTDOWN)
                app.completion.finished()
                assert app.completion.dialog is not None
                app.completion.cancel()
                shutdown.assert_not_called()
                assert app.completion.timer is None and app.completion.dialog is None
                app.completion.choice.set(SHUTDOWN)
                app.completion.finished()
                root.after_cancel(app.completion.timer)
                app.completion.deadline = 0
                with patch.object(app, "close") as close:
                    app.completion.tick()
                    wait(root, lambda: close.called)
                shutdown.assert_called_once()
            app.source.set(str(source / "C normal.mp4"))
            app.full.set(True)
            app.method.set("pulse_fast")
            app.completion.choice.set(CLOSE)
            with patch.object(app, "close") as close:
                app.start_export()
                wait(root, lambda: close.called)
            assert gui.load_settings()["method"] == "pulse_fast"
            assert app.completion.choice.get() == NOTHING
        finally:
            root.destroy()

assert all(path.stat().st_mtime_ns == start for path, start in model_times.items())
print("Verified portable layout, in-place models, batch exports, VFR audio sync and finish actions.")
