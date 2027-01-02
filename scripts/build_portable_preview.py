"""Build and smoke-test the portable Windows preview."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/scalerina"))

from setup_backend import ONNX_WEIGHTS, tar_command
from version import VERSION

UPSTREAM_MODEL_URLS = {
    "remaster_drunet": (
        "https://huggingface.co/seantempesta/remaster-drunet/resolve/"
        "018e7815aa8ef6e3eb6433d2572433d4f36e180e/drunet_student.onnx"
    ),
    "spankendata": (
        "https://raw.githubusercontent.com/terrainer/AI-Upscaling-Models/"
        "dfffba6fcf4f36479605e3922435263ef23b2238/4xSPANkendata/4xSPANkendata_fp32.onnx"
    ),
    "nerve": (
        "https://huggingface.co/Phips/NERVE/resolve/"
        "81bcc4d03fd384682d45896bfc846239bee9df2c/onnx/"
        "4x_NERVE_OTF_gan_1x3xHxW_fp32_op20.onnx"
    ),
    "pulse_fast": (
        "https://huggingface.co/Phips/PULSE/resolve/"
        "88198f08a21166c9b934cdca4760eaf1a250cb9d/onnx/2x_pulse_fast.onnx"
    ),
}

REMASTER_SOURCE_SHA256 = "b366ac68ed8e30a5d5a4db7776219ea3bd72929a81a53ef3b6f7e8fd0703206a"

INPUTS = ROOT / "build" / "preview-inputs"
DIST = ROOT / "dist"
ARCHIVE = f"Scalerina_{VERSION}_Windows_x64"
DEPENDENCIES = (
    "numpy==2.4.1",
    "onnxruntime==1.32.0",
    "truststore==0.10.5",
    "psutil==7.2.2",
    "Pillow==13.0.0",
    "customtkinter==5.2.2",
    "darkdetect==0.8.0",
    "packaging==26.0",
)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def bundle_ffmpeg(application):
    archive = INPUTS / "ffmpeg.7z"
    if sha256(archive) != "835b9a733445ba7a56a37a26cf7bde84e2f3ce7da2a8ec984276bb2abb1b922c":
        raise ValueError("Unexpected SHA-256 for the FFmpeg archive")
    target = application / "tools"
    target.mkdir(exist_ok=True)
    member = "ffmpeg-9.1-essentials_build/bin/"
    names = ("ffmpeg.exe", "ffprobe.exe")
    with TemporaryDirectory(dir=ROOT / "build") as folder:
        subprocess.run([tar_command(), "-xf", str(archive), "-C", folder,
                        *(member + name for name in names)], check=True)
        for name in names:
            shutil.move(str(Path(folder) / member / name), target / name)


def bundle_upstream_model(method, directory, build_dependencies):
    weight = ONNX_WEIGHTS[method]
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as folder:
        model = Path(folder) / weight.path
        is_remaster = method == "remaster_drunet"
        downloaded = Path(folder) / "source.onnx" if is_remaster else model
        with urlopen(UPSTREAM_MODEL_URLS[method], timeout=60) as source, downloaded.open("wb") as output:
            shutil.copyfileobj(source, output)
        if is_remaster:
            if sha256(downloaded) != REMASTER_SOURCE_SHA256:
                raise ValueError(f"Unexpected SHA-256 for the original model: {weight.path}")
            subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_restoration_model.py"),
                            str(downloaded), str(model), build_dependencies], check=True)
        if model.stat().st_size != weight.size or sha256(model) != weight.sha256:
            raise ValueError(f"Unexpected model size or SHA-256: {weight.path}")
        model.replace(directory / weight.path)


def bundle_archive_model(method, archive, directory):
    directory.mkdir(parents=True, exist_ok=True)
    weight = ONNX_WEIGHTS[method]
    entry = archive.getinfo(weight.path)
    if entry.file_size != weight.size:
        raise ValueError(f"Unexpected model file size: {weight.path}")
    destination = directory / weight.path
    with archive.open(entry) as source, destination.open("wb") as output:
        shutil.copyfileobj(source, output)
    if sha256(destination) != weight.sha256:
        raise ValueError(f"Unexpected model SHA-256: {weight.path}")


def bundle_models(application):
    models = application / "models" / "onnx"
    models.mkdir(parents=True)
    assets = ROOT / "build" / "model-assets"
    with (ZipFile(assets / "scalerina-models.zip") as original,
          ZipFile(assets / "multijpg-models.zip") as multijpg,
          ZipFile(assets / "multijpg-ldl-models.zip") as multijpg_ldl,
          TemporaryDirectory(prefix="scalerina-onnx-build-") as build_dependencies):
        subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                        "--target", build_dependencies, "onnx==1.19.1"], check=True)
        special_archives = {"nomos_multijpg": multijpg, "nomos_multijpg_ldl": multijpg_ldl}
        for method, weight in ONNX_WEIGHTS.items():
            if method == "rgb_max_denoise":
                source = ROOT / "model-assets" / weight.path
                if source.stat().st_size != weight.size or sha256(source) != weight.sha256:
                    raise ValueError(f"Unexpected model size or SHA-256: {weight.path}")
                shutil.copyfile(source, models / weight.path)
            elif method in UPSTREAM_MODEL_URLS:
                bundle_upstream_model(method, models, build_dependencies)
            else:
                bundle_archive_model(method, special_archives.get(method, original), models)


def bundle_python(target):
    base = Path(sys.base_prefix)
    target.mkdir(parents=True)
    exclusions = shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc")
    for name in ("Lib", "DLLs", "tcl", "include", "libs"):
        shutil.copytree(base / name, target / name, ignore=exclusions)
    for name in ("python.exe", "pythonw.exe", "python3.dll", "python312.dll", "LICENSE.txt"):
        shutil.copy2(base / name, target / name)
    for file in base.glob("vcruntime*.dll"):
        shutil.copy2(file, target)
    subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-compile",
                    "--target", str(target / "Lib" / "site-packages"), *DEPENDENCIES], check=True)


def verify_archive(archive, extracted):
    with ZipFile(archive) as content:
        # Reading each full ZIP member during extraction also verifies its CRC.
        content.extractall(extracted)
    application = extracted / "Scalerina"
    subprocess.run([sys.executable, str(ROOT / "tests" / "portable_guides.py"), str(application)], check=True)
    internal = application / "_internal"
    subprocess.run(["pwsh", "-NoProfile", "-File", str(ROOT / "tests" / "windows_launcher.ps1"),
                    str(application)], cwd=extracted, check=True)
    python = internal / "runtime" / "python" / "python.exe"
    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "windows_cpu_export.py"),
                    str(internal), *ONNX_WEIGHTS], cwd=application, check=True)
    subprocess.run([str(python), "-I", "-B", "-c", """
import sys
from pathlib import Path
import tkinter as tk

sys.path.insert(0, str(Path.cwd() / "_internal"))
from app import App, DEVICES
from workflows import CPU_DEVICE, GPU_DEVICE, METHODS, methods_for_device

root = tk.Tk()
root.withdraw()
try:
    app = App(root)
    assert app.device.get() == DEVICES[0], app.device.get()
    app.device.set(GPU_DEVICE)
    assert set(app.method_menu.choices) == set(methods_for_device(GPU_DEVICE))
    assert app.methods() == ("nomos_strong",), app.methods()
    assert app.full.get()
    assert app.start.get() == "00:00:00", app.start.get()
    assert app.length.get() == "00:00:10", app.length.get()
    assert str(app.length_entry.cget("state")) == "disabled"
    app.full.set(False)
    app.cut_state()
    assert str(app.length_entry.cget("state")) == "normal"
    app.device.set(CPU_DEVICE)
    assert set(app.method_menu.choices) == set(methods_for_device(CPU_DEVICE))
    assert app.methods() == ("nomos_strong",), app.methods()
    from model_hints import DESCRIPTIONS, pointer_work_area
    from unittest.mock import patch
    from app import load_settings
    from language import translate
    last_method = tuple(app.method_menu.choices)[-1]
    assert set(METHODS) == set(DESCRIPTIONS)
    assert "flashvsr_turbo" in METHODS and "flashvsr_turbo" not in app.method_menu.choices
    app.device.set(GPU_DEVICE)
    assert "flashvsr_turbo" in app.method_menu.choices
    app.device.set(CPU_DEVICE)
    app.quality.set("Hoch")
    app.aspect.set("4:3")
    app.adjustment.set("Beschneiden")
    app.crop_rect = (160, 120, 12, 6)
    for code, name, heading, quality in (("en", "English", "Method", "High"),
                                         ("de", "Deutsch", "Verfahren", "Hoch")):
        app.language_name.set(name)
        app.change_language()
        assert load_settings()["language"] == code
        assert app.results.heading("model", "text") == heading
        assert app.choices[0].display.get() == quality
        assert app.crop_rect == (160, 120, 12, 6)
        assert app.current_framing().mode == "Beschneiden"
        assert app.methods() == ("nomos_strong",)
        menu, item = app.method_menu.choices[last_method]
        menu.activate(item)
        menu.event_generate("<<MenuSelect>>")
        app.model_hints.schedule(last_method)
        app.model_hints.control.after_cancel(app.model_hints.timer)
        left, top = root.winfo_vrootx(), root.winfo_vrooty()
        right = left + root.winfo_vrootwidth()
        bottom = top + root.winfo_vrootheight()
        pointer = (left + 80, top + 80) if code == "en" else (right - 1, bottom - 1)
        work_left, work_top, work_right, work_bottom = pointer_work_area(root, *pointer)
        points = [pointer]
        corner = work_right - 1, work_bottom - 1
        if code == "de" and corner != pointer:
            points.append(corner)
        for index, point in enumerate(points):
            if index:
                app.model_hints.schedule(last_method)
                app.model_hints.control.after_cancel(app.model_hints.timer)
            with patch.object(tk.Misc, "winfo_pointerxy", return_value=point):
                app.model_hints.show()
            root.update_idletasks()
            hint = app.model_hints.window
            tip, = hint.winfo_children()
            assert tip.cget("text") == DESCRIPTIONS[last_method][int(code == "en")]
            if code == "en":
                assert (hint.winfo_rootx(), hint.winfo_rooty()) == (pointer[0] + 14, pointer[1] + 18)
            else:
                assert hint.winfo_rootx() + hint.winfo_width() == work_right - 1 - 14
                assert hint.winfo_rooty() + hint.winfo_height() == work_bottom - 1 - 18
            assert work_left <= hint.winfo_rootx() < hint.winfo_rootx() + hint.winfo_width() <= work_right
            assert work_top <= hint.winfo_rooty() < hint.winfo_rooty() + hint.winfo_height() <= work_bottom
            app.model_hints.hide()
            assert app.model_hints.window is None
    from fractions import Fraction
    from types import SimpleNamespace
    from PIL import Image
    from crop_preview import CropPreview
    from engine import Video
    from framing import ASPECT_CHOICES
    source = Path.cwd() / "_internal" / "assets" / "scalerina.ico"
    app.source.set(str(source))
    app.source_video = Video(320, 240, Fraction(25), 4, 0, False, False, False)
    app.probed_source = str(source)
    app.aspect.set(ASPECT_CHOICES[0])
    assert str(app.crop_button.cget("state")) == "normal"
    def open_preview():
        with patch.object(CropPreview, "request"):
            app.choose_crop()
        preview = app.crop_preview
        root.update_idletasks()
        preview.image = Image.new("RGB", (320, 240))
        preview.render()
        return preview
    preview = open_preview()
    x, y = preview.handles["w"]
    sx = preview.display_box[2]
    preview.begin_drag(SimpleNamespace(x=x, y=y))
    preview.drag_to(SimpleNamespace(x=x+8*sx, y=y))
    assert preview.geometry() == (312, 240, 8, 0)
    preview.apply()
    assert "320 × 240 · Ausschnitt 312 × 240" in app.info.get()
    app.language_name.set("English")
    app.change_language()
    assert "Crop 312 × 240" in app.info.get()
    preview = open_preview()
    preview.reset()
    preview.close()
    assert app.crop_rect == (312, 240, 8, 0)
    preview = open_preview()
    preview.reset()
    preview.apply()
    assert app.crop_rect is None and "Crop" not in app.info.get()
    app.set_busy(True)
    with patch("app.messagebox.askyesno", return_value=False):
        app.close()
        assert not app.closing and not app.cancel.is_set()
    with patch("app.messagebox.askyesno", return_value=True) as confirm:
        app.close()
        app.close()
        assert app.closing and app.cancel.is_set() and confirm.call_count == 1
        assert app.status.original == "Programm wird beendet …"
    with patch.object(root, "destroy") as destroy:
        app.events.put(("done", "Abgebrochen", None))
        app.poll()
        destroy.assert_called_once_with()
    print("Packaged GUI verified model hints, DE/EN switching, export selections and test clip.")
finally:
    root.destroy()
"""], cwd=application, check=True)
    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "release_smoke.py"),
                    str(application)], cwd=application, check=True)

    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "resume_export.py"),
                    str(internal)], cwd=application, check=True)
    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "windows_video_diffusion_export.py"),
                    str(internal)], cwd=application, check=True)

    manifest = json.loads((internal / "portable_preview.json").read_text(encoding="utf-8"))
    assert manifest == {"version": VERSION, "revision": os.environ.get("GITHUB_SHA", ""),
                        "flashvsr_turbo": True}
    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "windows_flashvsr_export.py"),
                    str(internal)], cwd=application, check=True)
    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "windows_flashvsr_runtime.py"),
                    str(internal)], cwd=application, check=True)
    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "windows_recavsr_startup.py"),
                    str(internal)], cwd=application, check=True)


def main():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Windows with CPython 3.12 to build Scalerina")
    DIST.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="scalerina-stage-", dir=ROOT / "build") as folder:
        stage = Path(folder)
        app = stage / "Scalerina"
        internal = app / "_internal"
        shutil.copytree(ROOT / "src/scalerina", internal, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(ROOT / "assets", internal / "assets")
        shutil.copytree(ROOT / "licenses", app / "licenses")
        manifest = {"version": VERSION, "revision": os.environ.get("GITHUB_SHA", ""),
                    "flashvsr_turbo": True}
        (internal / "portable_preview.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        bundle_models(app)
        bundle_ffmpeg(app)
        bundle_python(internal / "runtime" / "python")
        subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm",
                        "--onedir", "--windowed", "--noupx", "--name", "Scalerina",
                        "--icon", str(ROOT / "assets/scalerina.ico"),
                        "--collect-data", "customtkinter",
                        "--distpath", str(stage / "frozen"), "--workpath", str(stage / "work"),
                        "--specpath", str(stage), str(ROOT / "src/scalerina/app.py")], check=True)
        shutil.copytree(stage / "frozen/Scalerina", app, dirs_exist_ok=True)
        import importlib.metadata
        dist = importlib.metadata.distribution("PyInstaller")
        license_file = next(f for f in dist.files if f.name == "COPYING.txt")
        shutil.copy2(dist.locate_file(license_file), app / "licenses/PyInstaller-COPYING.txt")
        from portable_layout import install
        install(app)
        archive = Path(shutil.make_archive(str(DIST / ARCHIVE), "zip", stage, app.name))
    from package_guard import verify
    verify(archive)
    with TemporaryDirectory(prefix="Scalerina ZIP Test ", dir=ROOT / "build") as folder:
        verify_archive(archive, Path(folder))
    print(f"{archive.name} | {archive.stat().st_size} bytes | SHA-256 {sha256(archive)}")


if __name__ == "__main__":
    main()
