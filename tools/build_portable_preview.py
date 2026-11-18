"""Build and smoke-test the portable Windows CPU and EDVR-M preview."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "build" / "preview-inputs"
DIST = ROOT / "dist"
ARCHIVE = "Scalerina_0.1_Windows_x64_Portable_CPU_EDVR_Test_320x240"
DEPENDENCIES = (
    "numpy==2.4.1",
    "onnxruntime==1.32.0",
    "truststore==0.10.5",
    "Pillow==13.0.0",
    "customtkinter==5.2.2",
    "darkdetect==0.8.0",
    "packaging==26.0",
)
STATIC_MODELS = {
    "4xPurePhoto-Span.onnx": "c682871242f6b95775a824b6d17515ca0edf2768bed3c462e5daf093d91787d1",
    "2xLiveActionV1_SPAN_490000.onnx": "bfa72f3c6347076aed140d0836cee30c27ea434c047beeaf9466469483836ecc",
    "4x-ClearRealityV1.onnx": "58381c8df79457670dbb286d36921a044c506eacfe8826bbb6aefc644826f91a",
}
GPU_SIZES = {(320, 240), (352, 288)}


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
    for name, expected_hash in STATIC_MODELS.items():
        copy_checked(INPUTS / name, models / name, expected_hash)
    edvr = INPUTS / "edvr" / "bundled_models"
    manifest = edvr / "edvr_weights.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if len(entries) != len(GPU_SIZES) or {(row["width"], row["height"]) for row in entries} != GPU_SIZES:
        raise ValueError("Unexpected EDVR-M model dimensions")
    for row in entries:
        name = f"edvrm_x4_{row['width']}x{row['height']}_frames5.onnx"
        model = edvr / name
        if model.stat().st_size != row["size"]:
            raise ValueError(f"Unexpected file size for {model.name}")
        copy_checked(model, models / name, row["sha256"])
    shutil.copy2(manifest, models)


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
                    str(internal), "purephoto", "liveaction", "clearreality"], cwd=application, check=True)
    subprocess.run([str(python), "-I", "-B", "-c", """
import sys
from pathlib import Path
import tkinter as tk

sys.path.insert(0, str(Path.cwd() / "_internal"))
from app import App
from workflows import CPU_DEVICE, EDVR_METHOD, GPU_DEVICE

root = tk.Tk()
root.withdraw()
try:
    app = App(root)
    assert app.device.get() == GPU_DEVICE, app.device.get()
    assert set(app.method_labels.values()) == {"purephoto", "liveaction", "clearreality", EDVR_METHOD}, app.method_labels
    assert app.methods() == ("purephoto",), app.methods()
    assert set(app.edvr_sizes) == {(320, 240), (352, 288)}, app.edvr_sizes
    assert not app.full.get()
    assert app.start.get() == "00:00:00", app.start.get()
    assert app.length.get() == "00:00:10", app.length.get()
    assert str(app.length_entry.cget("state")) == "normal"
    app.device.set(CPU_DEVICE)
    assert set(app.method_labels.values()) == {"purephoto", "liveaction", "clearreality"}, app.method_labels
    assert app.methods() == ("purephoto",), app.methods()
    print("Packaged GUI started; NVIDIA default, 10-second test clip and CPU selection verified.")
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
        subprocess.run(["go", "build", "-trimpath", "-ldflags", "-H=windowsgui",
                        "-o", str(app / "Scalerina.exe"), "src/launcher_windows.go"], cwd=ROOT, check=True)
        shutil.copy2(ROOT / "docs" / "portable-preview.txt", app / "Liesmich.txt")
        archive = Path(shutil.make_archive(str(DIST / ARCHIVE), "zip", stage, app.name))
    with TemporaryDirectory(prefix="Scalerina ZIP Test ", dir=ROOT / "build") as folder:
        verify_archive(archive, Path(folder))
    print(f"{archive.name} | {archive.stat().st_size} bytes | SHA-256 {sha256(archive)}")


if __name__ == "__main__":
    main()
