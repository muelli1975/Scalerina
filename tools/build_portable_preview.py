"""Build and smoke-test the portable Windows preview."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from setup_backend import ONNX_TWO_PASS_WEIGHTS, ONNX_WEIGHTS

INPUTS = ROOT / "build" / "preview-inputs"
DIST = ROOT / "dist"
ARCHIVE = "Scalerina_0.1_Windows_x64_Portable_Test"
DEPENDENCIES = (
    "numpy==2.4.1",
    "onnxruntime==1.32.0",
    "truststore==0.10.5",
    "Pillow==13.0.0",
    "customtkinter==5.2.2",
    "darkdetect==0.8.0",
    "packaging==26.0",
)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def copy_checked(source, destination, expected_hash):
    if sha256(source) != expected_hash:
        raise ValueError(f"Unexpected SHA-256 for {source.name}")
    shutil.copy2(source, destination)


def bundle_models(internal):
    models = internal / "bundled_models"
    models.mkdir()
    shutil.copytree(INPUTS / "realbasicvsr", models / "realbasicvsr")
    weights = (*ONNX_WEIGHTS.values(), *ONNX_TWO_PASS_WEIGHTS.values())
    with ZipFile(ROOT / "build" / "model-assets" / "scalerina-models.zip") as archive:
        for weight in weights:
            entry = archive.getinfo(weight.path)
            if entry.file_size != weight.size:
                raise ValueError(f"Unexpected model file size: {weight.path}")
            destination = models / weight.path
            with archive.open(entry) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)
            if sha256(destination) != weight.sha256:
                raise ValueError(f"Unexpected model SHA-256: {weight.path}")


def bundle_python(target):
    base = Path(sys.base_prefix)
    target.mkdir(parents=True)
    exclusions = shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc")
    for name in ("Lib", "DLLs", "tcl"):
        shutil.copytree(base / name, target / name, ignore=exclusions)
    for name in ("python.exe", "pythonw.exe", "python3.dll", "python312.dll", "LICENSE.txt"):
        shutil.copy2(base / name, target / name)
    for file in base.glob("vcruntime*.dll"):
        shutil.copy2(file, target)
    subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-compile",
                    "--target", str(target / "Lib" / "site-packages"), *DEPENDENCIES], check=True)


def verify_archive(archive, extracted):
    with ZipFile(archive) as content:
        invalid = content.testzip()
        if invalid is not None:
            raise ValueError(f"ZIP CRC check failed for {invalid}")
        content.extractall(extracted)
    application = extracted / "Scalerina"
    internal = application / "_internal"
    python = internal / "runtime" / "python" / "python.exe"
    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "windows_cpu_export.py"),
                    str(internal), "--two-pass", *ONNX_WEIGHTS, "realbasicvsr"], cwd=application, check=True)
    subprocess.run([str(python), "-I", "-B", "-c", """
import sys
from pathlib import Path
import tkinter as tk
from time import monotonic, sleep
from tkinter import ttk

sys.path.insert(0, str(Path.cwd() / "_internal"))
from app import App
from workflows import CPU_DEVICE, GPU_DEVICE, METHODS
sys.path.insert(0, str(Path.cwd() / "_internal" / "realbasic_dml"))
import onnxruntime as dml
assert "DmlExecutionProvider" in dml.get_available_providers(), dml.get_available_providers()

root = tk.Tk()
root.withdraw()
try:
    app = App(root)
    assert app.device.get() == GPU_DEVICE, app.device.get()
    assert set(app.method_labels.values()) == set(METHODS), app.method_labels
    assert app.method_combo["values"] == tuple(app.method_labels)
    assert int(app.method_combo["height"]) == 10 < len(METHODS)
    assert app.methods() == ("purephoto",), app.methods()
    assert not app.full.get()
    assert app.start.get() == "00:00:00", app.start.get()
    assert app.length.get() == "00:00:10", app.length.get()
    assert str(app.length_entry.cget("state")) == "normal"
    app.device.set(CPU_DEVICE)
    assert set(app.method_labels.values()) == set(METHODS), app.method_labels
    assert app.method_combo["values"] == tuple(app.method_labels)
    assert int(app.method_combo["height"]) == 10 < len(METHODS)
    assert app.methods() == ("purephoto",), app.methods()
    combo = app.method_combo
    popup = root.tk.call("ttk::combobox::PopdownWindow", str(combo))
    root.tk.call("ttk::combobox::ConfigureListbox", str(combo))
    scrollbar = f"{popup}.f.sb"
    assert root.tk.call("winfo", "manager", scrollbar) == "grid"
    scroll_style = str(root.tk.call(scrollbar, "cget", "-style")) or "Vertical.TScrollbar"
    style = ttk.Style(root)
    for option, color in (("background", "#333333"), ("troughcolor", "#181818"), ("arrowcolor", "#b8b8b8")):
        assert style.lookup(scroll_style, option) == color
    assert style.lookup(scroll_style, "background", ("active",)) == "#282828"
    from model_hints import DESCRIPTIONS
    from app import load_settings
    from language import translate
    assert set(METHODS) <= set(DESCRIPTIONS)
    app.quality.set("Hoch")
    app.aspect.set("4:3")
    app.adjustment.set("Beschneiden")
    app.crop_position = (0.2, 0.7)
    for code, name, heading, quality in (("en", "English", "Method", "High"),
                                         ("de", "Deutsch", "Verfahren", "Hoch")):
        app.language_name.set(name)
        app.change_language()
        assert load_settings()["language"] == code
        assert app.results.heading("model", "text") == heading
        assert app.choices[0].display.get() == quality
        assert app.crop_position == (0.2, 0.7)
        assert app.current_framing().mode == "Beschneiden"
        assert app.methods() == ("purephoto",)
        root.deiconify()
        root.update()
        root.tk.call("ttk::combobox::Post", str(combo))
        listing = f"{popup}.f.l"
        root.tk.call(listing, "see", "end")
        root.update()
        bounds = root.tk.call(listing, "bbox", "end")
        assert len(bounds) == 4, bounds
        root.tk.call("event", "generate", listing, "<Motion>", "-x", 5, "-y", int(bounds[1]) + 2)
        deadline = monotonic() + 3
        while app.model_hints.window is None and monotonic() < deadline:
            root.update()
            sleep(0.03)
        assert app.model_hints.key == "realbasicvsr"
        tip, = app.model_hints.window.winfo_children()
        assert tip.cget("text") == DESCRIPTIONS["realbasicvsr"][int(code == "en")]
        root.tk.call("ttk::combobox::Unpost", str(combo))
        root.update()
        assert app.model_hints.window is None
    print("Packaged GUI verified model hints, DE/EN switching, export selections and test clip.")
finally:
    root.destroy()
"""], cwd=application, check=True)


def main():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("The preview is built on Windows with CPython 3.12")
    DIST.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="scalerina-stage-", dir=ROOT / "build") as folder:
        stage = Path(folder)
        app = stage / "Scalerina"
        internal = app / "_internal"
        shutil.copytree(ROOT / "src", internal, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(ROOT / "licenses", internal / "licenses")
        (internal / "portable_preview.json").write_text("{}\n", encoding="utf-8")
        bundle_models(internal)
        copy_checked(INPUTS / "ffmpeg.7z", internal / "ffmpeg.7z",
                     "4705843ccaaf54257c16ad90f3e952ece33c17df964ecf7bfdbb0f49c7171077")
        bundle_python(internal / "runtime" / "python")
        subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-deps",
                        "--no-compile", "--target", str(internal / "realbasic_dml"),
                        "onnxruntime-directml==1.24.4"], check=True)
        subprocess.run(["go", "build", "-trimpath", "-ldflags", "-H=windowsgui",
                        "-o", str(app / "Scalerina.exe"), "src/launcher_windows.go"], cwd=ROOT, check=True)
        shutil.copy2(ROOT / "docs" / "portable-preview.txt", app / "Liesmich.txt")
        archive = Path(shutil.make_archive(str(DIST / ARCHIVE), "zip", stage, app.name))
    with TemporaryDirectory(prefix="Scalerina ZIP Test ", dir=ROOT / "build") as folder:
        verify_archive(archive, Path(folder))
    print(f"{archive.name} | {archive.stat().st_size} bytes | SHA-256 {sha256(archive)}")


if __name__ == "__main__":
    main()
