"""Exercise folder export, VFR timing and optional finish actions in the extracted app."""
from errno import ENOTSUP
from pathlib import Path
import runpy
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
from setup_backend import SetupPlan
from completion import CHOICES, CLOSE, NOTHING, SHUTDOWN
from engine import Cancelled, ModelResult, capture, commit_result, probe, tool
from setup_backend import ONNX_WEIGHTS
from workflows import CPU_DEVICE, LANCZOS

models = application / "models" / "onnx"
expected = {weight.path for weight in ONNX_WEIGHTS.values()}
assert {path.name for path in models.glob("*.onnx")} == expected
assert (application / "licenses" / "LiveActionV1-SPAN-Model.txt").is_file()
for name in ("tools", "bundled_models", "licenses"):
    assert not (application / "_internal" / name).exists(), name
for name in ("ffmpeg", "ffprobe"):
    assert Path(tool(name)).parent == application / "tools", tool(name)
# Measure real RGB-to-MP4 output using the extracted worker and packaged tools.
sdr = runpy.run_path(str(Path(__file__).with_name("test_sdr_color.py")), run_name="packaged_sdr")
sdr["SDRWriterTest"]("test_mp4_display_levels_and_tags").debug()
print("SDR patch levels and BT.709 stream tags verified", flush=True)
model_times = {path: path.stat().st_mtime_ns for path in models.glob("*.onnx")}


class TestWindow(tk.Tk):
    """Close each test interpreter cleanly, including application-initiated exits."""

    def destroy(self):
        for token in self.tk.splitlist(self.tk.call("after", "info")):
            self.tk.call("after", "cancel", token)
        super().destroy()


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


def verify_preload(root, app):
    app.device.set(CPU_DEVICE)
    assert not app.source.get()
    downloads = app.preloads

    from preload_models import PreloadDialog, PreloadOption
    from types import SimpleNamespace
    from unittest.mock import Mock

    dialog = PreloadDialog(root, CPU_DEVICE, excluded=None)
    try:
        assert tuple(dialog.values) == tuple(key for key in app.method_menu.choices if key != LANCZOS)
        root.update_idletasks()
        assert app.download_button.master is app.method_button.master
        assert app.download_button.grid_info()["row"] == app.method_button.grid_info()["row"]
        device, = app.method_button.master.grid_slaves(row=1, column=1)
        assert app.download_button.winfo_rootx() >= device.winfo_rootx() + device.winfo_width()
        # A late size check must respect a user's explicit selection.
        dialog.select_all(False)
        wait(root, lambda: len(dialog.options) == len(ONNX_WEIGHTS))
        assert not dialog.selection() and dialog.submit.instate(["disabled"])
        dialog.select_all(True)
        assert set(dialog.selection()) == set(ONNX_WEIGHTS)
        assert "Kein Download erforderlich" in dialog.total.get()
        assert dialog.runtime.get() == "Laufzeit bereits eingerichtet"
    finally:
        dialog.destroy()

    def choose_installed():
        for dialog in root.winfo_children():
            if isinstance(dialog, PreloadDialog) and len(dialog.options) == len(ONNX_WEIGHTS):
                dialog.apply()
                return
        root.after(25, choose_installed)

    root.after(25, choose_installed)
    with patch.object(app, "confirm_downloads", side_effect=AssertionError("Selection already approved")):
        app.download_button.invoke()
        assert downloads.active and not downloads.conflicts("nomos_strong")
        assert downloads.methods == ()  # All bundled, present and preselected.
        downloads.dismiss()
        assert downloads.window.state() == "withdrawn"
        app.download_button.invoke()
        wait(root, lambda: not downloads.active)
        assert downloads.message == "Einrichtung abgeschlossen."
        downloads.dismiss()
    assert not app.busy and not app.resume_file.exists() and not app.results.get_children()

    file = Mock()
    quoted = SetupPlan({"clearreality": (file,)}, {"test.onnx": 10})
    revised = SetupPlan(quoted.files, {"test.onnx": 15})
    app.busy = True
    app.job = SimpleNamespace(method="nomos_strong")
    with (patch("preload_models.choose", return_value={"clearreality": PreloadOption(quoted, False)}),
          patch("preload_models.setup_plan", return_value=revised),
          patch.object(app, "confirm_downloads", side_effect=AssertionError("Unexpected modal confirmation"))):
        app.download_button.invoke()
        assert downloads.conflicts("clearreality") and not downloads.conflicts("pulse_fast")
        downloads.dismiss()
        wait(root, lambda: downloads.answer is not None)
        assert downloads.window.state() != "withdrawn" and downloads.accept.winfo_manager() == "pack"
        assert "15 Byte" in downloads.detail
        file.fetch.assert_not_called()
        downloads.accept.invoke()
        wait(root, lambda: downloads.pending is not None)
        file.fetch.assert_called_once()
        assert not downloads.installing and not downloads.conflicts("clearreality")
        downloads.abort()
        wait(root, lambda: not downloads.active)
        assert downloads.message.startswith("Einrichtung abgebrochen")
        downloads.dismiss()
    app.busy = False
    app.job = None
    app.update_download_controls()


def verify_result_headings(tree):
    from tkinter import ttk
    from theme import GOLD_LIGHT, PANEL_BG

    style = ttk.Style(tree)
    for state in ((), ("active",), ("pressed", "active")):
        assert style.lookup("Treeview.Heading", "background", state) == PANEL_BG
        assert style.lookup("Treeview.Heading", "foreground", state) == GOLD_LIGHT
    for column in tree["columns"]:
        assert not tree.heading(column, "command")

    normal, last = tree._root()._heading_rules
    for image in (normal, last):
        w, h = image.width(), image.height()
        # Exclude two pixels per side. Tiny centre tiles slow every redraw.
        assert w - 4 >= 64 and h - 4 >= 16, (w, h)
        for x in (0, w // 2, w - 3, w - 2, w - 1):
            for y in (0, h // 2, h - 3, h - 2, h - 1):
                edge = y >= h - 2 or (image is normal and x >= w - 2)
                assert image.transparency_get(x, y) == (not edge), (x, y)


def verify_busy_table(root, app):
    """Use the mapped table while the second job is running or paused."""
    tree = app.results
    root.update()
    assert app.busy and tree.winfo_viewable()
    assert tree.get_children() == ("1", "2")
    before = tuple(tree.get_children())
    for col in tree["columns"]:
        x, y, width, _ = tree.bbox("1", col)
        x += width // 2
        y //= 2
        assert tree.identify_region(x, y) == "heading"
        for event in ("<Motion>", "<ButtonPress-1>", "<ButtonRelease-1>"):
            tree.event_generate(event, x=x, y=y)
            root.update()
            verify_result_headings(tree)
            assert tree.get_children() == before
    tree.selection_set("2")
    tree.focus("2")
    root.event_generate("<Button-1>", x=0, y=0)
    root.update()
    assert not tree.selection() and not tree.focus()
    assert tree.get_children() == before


def verify_live_preview(root, app, clip):
    """Seek in the packaged decoder, wait for a new frame and close with Escape."""
    app.source.set(str(clip))
    app.inspect()
    wait(root, lambda: app.source_video is not None)
    app.crop_button.invoke()
    preview = app.crop_preview
    assert preview is not None
    def rendered():
        assert not preview.note.get().startswith("Kontrollbild konnte nicht")
        return preview.image is not None and preview.photo is not None
    wait(root, rendered)
    original = preview.image.tobytes()
    timeline = preview.timeline
    generation = preview.generation
    for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
        timeline.event_generate(event, x=timeline.winfo_width()//2, y=14)
    wait(root, lambda: preview.generation > generation and rendered())
    assert preview.image.tobytes() != original and 0 < preview.seconds < preview.end
    assert preview.apply_button.instate(["!disabled"])
    timeline.focus_force()
    root.update()
    timeline.event_generate("<Escape>")
    wait(root, lambda: app.crop_preview is None)
    assert preview.closed and root.grab_current() is None


def verify_progress_layout(root, app):
    root.update()
    window_size = root.winfo_width(), root.winfo_height()
    label = app.status_label
    remaining, = label.master.grid_slaves(row=0, column=1)
    line_height = label.winfo_reqheight()
    initial_status = app.status.original
    status_text = ("Video 123 von 456 · 2× NomosUni Compact OTF Medium (TensorRT) · "
                   "Video wird berechnet und kodiert … · 7542 / 24324 Frames · 23,4 FPS")
    # One sample can fit on a single line at the default width with Windows fonts.
    app.status.set(" · ".join((status_text, status_text)))
    app.remaining.set("Noch ca. 01:23:45")
    root.update()
    assert label.winfo_height() >= label.winfo_reqheight() > line_height
    assert label.winfo_pixels(label.cget("wraplength")) <= label.winfo_width()
    assert label.winfo_x() + label.winfo_width() < remaining.winfo_x()
    assert remaining.winfo_width() == remaining.winfo_reqwidth()
    assert (root.winfo_width(), root.winfo_height()) == window_size
    app.status.set(initial_status)
    app.remaining.set("")


def verify_failed_save_retry(folder, source):
    def fail_when_saving(_source, _output, _methods, _height, _start, _duration,
                         cancel, *_args, **_options):
        with cancel.save_window(folder / "retry-save-request"):
            while not cancel.saving.is_set():
                cancel.checkpoint()
                time.sleep(0.01)
            raise OSError("test checkpoint write failure")

    with patch.object(gui, "SETTINGS", folder / "failed-save-settings.json"):
        root = TestWindow()
        try:
            app = gui.App(root)
            app.device.set(CPU_DEVICE)
            app.source.set(str(source))
            app.output.set(str(folder / "retry-output"))
            app.method.set(LANCZOS)
            app.height.set("2×")
            with (patch.object(gui, "run_job", side_effect=fail_when_saving),
                  patch.object(app, "show_export_error") as error,
                  patch("app.messagebox.askyesno", return_value=True)):
                app.start_export()
                wait(root, lambda: app.pause_ready)
                app.pause_button.invoke()
                wait(root, lambda: app.paused)
                app.close()
                wait(root, lambda: not app.busy)
                error.assert_called_once()
            assert app.saved_job and app.resume_file.is_file() and not app.closing
            app.pause_button.invoke()
            wait(root, lambda: not app.busy)
            result, = app.result_details.values()
            assert result.output and result.output.is_file() and not app.resume_file.exists()
        finally:
            root.destroy()


def verify_pause_and_restart(folder, example):
    inputs = folder / "Pause inputs"
    inputs.mkdir()
    first, second = (inputs / name for name in ("first.mp4", "second.mp4"))
    for path in (first, second):
        shutil.copyfile(example, path)
    output = inputs / "output"
    output.mkdir()
    counter = folder / "frame-progress.txt"
    seen = []

    def simulate(path, _output, methods, _height, _start, _duration, cancel, update,
                 _on_start, on_result, **_options):
        seen.append(path)
        if path == second:
            update(None, None, "Vorbereiteter Ausschnitt wird geprüft …", None, "Vorbereiteter Ausschnitt wird geprüft …")
            update(1, 4, "MP4 wird kodiert …", 15, "MP4 wird kodiert …")
            with cancel.save_window(folder / "save-request"):
                capture([sys.executable, "-c",
                     "import subprocess,sys; subprocess.run(sys.argv[1:],check=True)",
                     sys.executable, "-c", """
import sys, time
with open(sys.argv[1], 'ab', buffering=0) as file:
    while True:
        file.write(b'1')
        time.sleep(0.03)
    """, str(counter)], cancel)
        result = output / path.name
        shutil.copyfile(path, result)
        on_result(ModelResult(methods[0], result, 1))

    with patch.object(gui, "SETTINGS", folder / "pause-settings.json"):
        root = TestWindow()
        app = gui.App(root)
        verify_progress_layout(root, app)
        app.device.set(CPU_DEVICE)
        app.height.set("2×")
        app.source.set(str(inputs))
        app.aspect.set("4:3")
        with patch.object(gui, "run_job", side_effect=simulate):
            app.start_export()
            wait(root, lambda: counter.is_file() and counter.stat().st_size >= 3 and app.pause_ready
                 and app.result_labels.get("2") == "MP4 wird kodiert …")
            assert app.results.set("2", "out") == "MP4 wird kodiert …"
            verify_busy_table(root, app)
            assert app.remaining.original == "Noch ca. 00:00:15"
            app.pause_button.invoke()
            wait(root, lambda: app.paused)
            assert app.results.set("2", "out") == "Export pausiert"
            verify_busy_table(root, app)
            assert app.remaining.original == ""
            frozen = counter.stat().st_size
            time.sleep(0.2)
            assert counter.stat().st_size == frozen
            assert app.pause_button.cget("text") == "Fortsetzen"
            app.pause_button.invoke()
            wait(root, lambda: not app.paused and counter.stat().st_size > frozen)
            app.pause_button.invoke()
            wait(root, lambda: app.paused)
            with patch("app.messagebox.askyesno", return_value=True):
                app.close()
            assert app.cancel_button.cget("text") == "Jetzt beenden"
            wait(root, lambda: (folder / "save-request").is_file())
            app.cancel_button.invoke()
            wait(root, lambda: not app.busy)
        assert (output / first.name).is_file() and not (output / second.name).exists()
        assert app.resume_file.is_file() and seen == [first, second]

        def finish(path, _output, methods, _height, _start, _duration, _cancel, _update,
                   _on_start, on_result, **_options):
            seen.append(path)
            result = output / path.name
            shutil.copyfile(path, result)
            on_result(ModelResult(methods[0], result, 1))

        root = TestWindow()
        try:
            app = gui.App(root)
            with patch.object(gui, "run_job", side_effect=finish):
                assert app.pause_button.cget("text") == "Fortsetzen"
                app.pause_button.invoke()
                wait(root, lambda: not app.busy)
            assert list(app.result_details) == ["1", "2"]
            assert seen == [first, second, second] and not app.resume_file.exists()
            assert app.output.get() == "" and app.current_framing().ratio == gui.parse_ratio("4:3")
        finally:
            root.destroy()


def verify_real_checkpoint(folder):
    """Two genuine encodes, restart from a saved batch, then cancel its active file."""
    import hashlib
    import json
    from tkinter import ttk
    from export_job import load_paused_job
    inputs = folder / "sources"
    inputs.mkdir()
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=25", "-frames:v", 12,
           "-c:v", "libx264", inputs/"a.mp4")
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=25", "-frames:v", 3600,
           "-c:v", "libx264", "-preset", "ultrafast", inputs/"b.mp4")

    def state(app, label):
        app.root.update()
        # An unconditional takefocus=True bypasses ttk's disabled-state check.
        assert app.method_button.instate(["disabled"]) == app.busy, label
        for advance in (tk.Misc.tk_focusNext, tk.Misc.tk_focusPrev):
            current = app.download_button
            visited = set()
            while current not in visited:
                visited.add(current)
                current = advance(current)
            assert current is app.download_button, (label, current)
            assert (app.method_button in visited) == (not app.busy), (label, advance)
        style = ttk.Style(app.root)
        items = []
        for button, role in [(app.export_button,"start"), (app.pause_button,"normal"),
                             (app.cancel_button,"danger")]:
            name = button.cget("style") or "TButton"
            assert style.layout(name)[0][0] == "Standard04."+role, (label,name,style.layout(name))
            assert button.bindtags().count("Standard04Keys") == 1
            items.append([button.cget("text"),button.winfo_width(),button.winfo_height(),
                          button.instate(["disabled"]),style.lookup(name,"foreground",("active",))])
        print("SCALERINA_CONTROLS",label,items,flush=True)
        return items

    def segment_count(job):
        path = job.checkpoint_dir / "2" / "parts.json"
        if not path.exists():
            return 0
        return len(json.loads(path.read_text(encoding="utf-8"))["parts"])

    with patch.object(gui,"SETTINGS",folder/"settings.json"):
        root = TestWindow()
        app = gui.App(root)
        app.device.set(CPU_DEVICE)
        app.method.set(LANCZOS)
        app.method_changed()
        app.height.set("480")
        app.source.set(str(inputs))
        app.output.set(str(folder/"output"))
        app.full.set(True)
        baseline = state(app, "idle")
        # Previous reference 52880138304 used the same Windows image at 96 dpi.
        if sys.platform=="win32" and app.layout_px(96)==96:
            assert [v[1:3] for v in baseline] == [[88,29]]*3,baseline
        protocol = folder/"trial.log"
        protocol.write_text("Test",encoding="utf-8")
        for via_key in (False,True):
            app.show_export_error("Export","Test",protocol)
            root.update()
            dialog = root.grab_current()
            assert isinstance(dialog,tk.Toplevel)
            def buttons(parent):
                for child in parent.winfo_children():
                    if isinstance(child,ttk.Button):
                        yield child
                    yield from buttons(child)
            close, = [b for b in buttons(dialog) if b.cget("text")=="Schließen"]
            role = close.cget("style")
            assert ttk.Style(root).layout(role)[0][0]=="Standard04.normal"
            assert close.bindtags().count("Standard04Keys")==1
            if via_key:
                close.focus_force()
                root.update()
                close.event_generate("<Escape>")
            else:
                close.invoke()
            root.update()
            assert not dialog.winfo_exists() and state(app,"after-dialog")==baseline
        app.export_button.invoke()
        job = app.job
        assert job and job.method == LANCZOS and len(job.sources)==2
        wait(root, lambda: not app.busy or (app.pause_ready and segment_count(job)>0))
        assert app.busy and "1" in app.result_details
        first = app.result_details["1"].output
        assert first and first.is_file()
        proof = hashlib.sha256(first.read_bytes()).hexdigest()
        verify_busy_table(root,app)
        live = state(app,"running")
        assert [x[3] for x in live] == [True,False,False]
        app.pause_button.invoke()
        wait(root,lambda:app.paused or not app.busy)
        assert app.paused
        verify_busy_table(root,app)
        paused = state(app,"paused")
        assert paused[1][0]=="Fortsetzen"
        saved = app.resume_file
        with patch.object(gui.messagebox,"askyesno",return_value=True) as confirm:
            app.close()
            confirm.assert_called_once()
            wait(root,lambda:not app.busy)
        loaded, done = load_paused_job(saved)
        assert loaded.resume_id==job.resume_id and list(done)==["1"]
        count = segment_count(loaded)
        assert count>0
        root = TestWindow()
        try:
            app = gui.App(root)
            restored = state(app,"restored")
            assert restored[1][0]=="Fortsetzen" and not restored[1][3]
            app.pause_button.invoke()
            wait(root,lambda:not app.busy or segment_count(loaded)>count)
            assert app.busy and app.job.resume_id==loaded.resume_id
            verify_busy_table(root,app)
            state(app,"resumed")
            app.cancel_button.invoke()
            wait(root,lambda:not app.busy)
            assert not saved.exists() and not loaded.checkpoint_dir.exists()
            assert list(loaded.output.glob("*.mp4"))==[first]
            assert hashlib.sha256(first.read_bytes()).hexdigest()==proof
            assert not list(loaded.output.glob(".scalerina-*"))
            assert baseline==state(app,"cancelled")
            print("REAL_RESUME",count,"completed segments preserved, continued, cancelled, first file unchanged",flush=True)
        finally:
            root.destroy()


if "--long-resume" in sys.argv:
    with TemporaryDirectory(prefix="scalerina-checkpoint-") as work:
        verify_real_checkpoint(Path(work))
    raise SystemExit(0)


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
    verify_pause_and_restart(folder, source / "C normal.mp4")
    verify_failed_save_retry(folder, source / "C normal.mp4")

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
        root = TestWindow()
        root.withdraw()
        try:
            app = gui.App(root)
            root.deiconify()
            assert app.methods() == ("nomos_strong",)
            verify_preload(root, app)
            root.update()
            assert app.height.get() == "1080" and app.full.get()
            verify_result_headings(app.results)
            verify_live_preview(root, app, constant)
            row = app.results.insert("", "end", values=("Test", "-", "test.mp4"))
            app.results.selection_set(row)
            app.results.focus(row)
            app.results.focus_force()
            root.event_generate("<Button-1>", x=0, y=0)
            root.update()
            assert not app.results.selection() and not app.results.focus()
            assert root.focus_get() is not app.results
            app.results.delete(row)
            info = app.source_info_label
            width, height = root.winfo_width(), root.winfo_height()
            root.geometry(f"{root.minsize()[0]}x{height}")
            root.update()
            one_line = info.winfo_reqheight()
            description = ("7680 × 4320 · Ausschnitt 6160 × 3890 · 119.880 fps · 12:47:58"
                           " · HDR · Variable Bildrate → Export mit konstanter Bildrate")
            app.info.set(description)
            root.update()
            assert app.info.get() == description
            assert info.winfo_height() >= info.winfo_reqheight() > one_line
            app.info.set("")
            root.geometry(f"{width}x{height}")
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

            assert list(app.method_menu.choices)[0] == LANCZOS
            app.method.set(LANCZOS)
            app.aspect.set(gui.ASPECT_CHOICES[-1])
            app.custom_aspect.set("4:3")
            app.adjustment.set("Beschneiden")
            app.crop_rect = (48, 48, 8, 8)
            app.source.set(str(source / "A variable.mp4"))
            assert app.current_framing() == gui.Framing()
            assert app.adjustment.get() == gui.ADJUSTMENTS[0] and not app.custom_aspect.get()
            app.full.set(True)
            assert "480" in gui.HEIGHTS
            app.height.set("480")
            app.output.set(str(folder / "Lanczos"))
            app.method_changed()
            assert app.method_display.get() == "Lanczos"
            app.start_export()
            wait(root, lambda: not app.busy)
            item, = app.result_details.values()
            assert item.output and "Lanczos" in item.output.name, item
            video = probe(item.output, Event())
            assert (video.width, video.height) == (480, 480)
            verify_av(item.output)
            app.height.set("2×")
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
            with patch.object(app, "close") as close, patch("completion.request_shutdown") as shutdown:
                app.start_export()
                assert app.busy and str(app.completion_selector.cget("state")) == "readonly"
                for action in (SHUTDOWN, CLOSE):
                    app.completion_selector.current(CHOICES.index(action))
                    app.completion_selector.event_generate("<<ComboboxSelected>>")
                    assert app.completion.choice.get() == action
                wait(root, lambda: not app.busy)
                close.assert_called_once()
                shutdown.assert_not_called()
                assert app.completion.dialog is None
            assert gui.load_settings()["method"] == "pulse_fast"
            assert app.completion.choice.get() == NOTHING
        finally:
            root.destroy()

assert all(path.stat().st_mtime_ns == start for path, start in model_times.items())
print("Verified portable layout, in-place models, batch exports, VFR audio sync and finish actions.")
