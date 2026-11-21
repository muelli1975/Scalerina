"""Build and smoke-test the portable Windows preview."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from setup_backend import ONNX_TWO_PASS_WEIGHTS, ONNX_WEIGHTS, tar_command

NERVE_URL = (
    "https://huggingface.co/Phips/NERVE/resolve/"
    "81bcc4d03fd384682d45896bfc846239bee9df2c/onnx/"
    "4x_NERVE_OTF_gan_1x3xHxW_fp32_op20.onnx"
)

INPUTS = ROOT / "build" / "preview-inputs"
DIST = ROOT / "dist"
ARCHIVE = "Scalerina_0.1_Windows_x64_Portable_Test"
TURBO_STAGE = ROOT / "build" / "flashvsr-plus"
TURBO_ARCHIVE = "Scalerina_0.1_Windows_x64_FlashVSR_Turbo_Test"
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


def bundle_ffmpeg(internal):
    archive = INPUTS / "ffmpeg.7z"
    if sha256(archive) != "4705843ccaaf54257c16ad90f3e952ece33c17df964ecf7bfdbb0f49c7171077":
        raise ValueError("Unexpected SHA-256 for the FFmpeg archive")
    target = internal / "tools"
    target.mkdir(exist_ok=True)
    member = "ffmpeg-9.0.2-essentials_build/bin/"
    names = ("ffmpeg.exe", "ffprobe.exe")
    with TemporaryDirectory(dir=ROOT / "build") as folder:
        subprocess.run([tar_command(), "-xf", str(archive), "-C", folder,
                        *(member + name for name in names)], check=True)
        for name in names:
            shutil.move(str(Path(folder) / member / name), target / name)


def bundle_models(internal):
    models = internal / "bundled_models"
    models.mkdir()
    assets = ROOT / "build" / "model-assets"
    with (ZipFile(assets / "scalerina-models.zip") as original,
          ZipFile(assets / "multijpg-models.zip") as multijpg):
        for method, single_pass in ONNX_WEIGHTS.items():
            if method == "nerve":
                destination = models / single_pass.path
                with urlopen(NERVE_URL, timeout=60) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if destination.stat().st_size != single_pass.size or sha256(destination) != single_pass.sha256:
                    raise ValueError(f"Unexpected model size or SHA-256: {single_pass.path}")
                continue
            archive = multijpg if method == "nomos_multijpg" else original
            for weight in (single_pass, ONNX_TWO_PASS_WEIGHTS[method]):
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
    subprocess.run([sys.executable, str(ROOT / "tests" / "portable_guides.py"), str(application)], check=True)
    internal = application / "_internal"
    subprocess.run(["pwsh", "-NoProfile", "-File", str(ROOT / "tests" / "windows_launcher.ps1"),
                    str(application)], cwd=extracted, check=True)
    python = internal / "runtime" / "python" / "python.exe"
    subprocess.run([str(python), "-I", "-B", str(ROOT / "tests" / "windows_cpu_export.py"),
                    str(internal), "--two-pass", *ONNX_WEIGHTS], cwd=application, check=True)
    subprocess.run([str(python), "-I", "-B", "-c", """
import sys
from pathlib import Path
import tkinter as tk
from time import monotonic, sleep
from tkinter import ttk

sys.path.insert(0, str(Path.cwd() / "_internal"))
from app import App
from workflows import CPU_DEVICE, GPU_DEVICE, METHODS, methods_for_device

root = tk.Tk()
root.withdraw()
try:
    app = App(root)
    assert app.device.get() == GPU_DEVICE, app.device.get()
    assert set(app.method_labels.values()) == set(methods_for_device(GPU_DEVICE)), app.method_labels
    assert app.method_combo["values"] == tuple(app.method_labels)
    assert int(app.method_combo["height"]) == len(app.method_labels)
    assert app.methods() == ("purephoto",), app.methods()
    assert not app.full.get()
    assert app.start.get() == "00:00:00", app.start.get()
    assert app.length.get() == "00:00:10", app.length.get()
    assert str(app.length_entry.cget("state")) == "normal"
    app.device.set(CPU_DEVICE)
    assert set(app.method_labels.values()) == set(methods_for_device(CPU_DEVICE)), app.method_labels
    assert app.method_combo["values"] == tuple(app.method_labels)
    assert int(app.method_combo["height"]) == len(app.method_labels)
    assert app.methods() == ("purephoto",), app.methods()
    combo = app.method_combo
    popup = root.tk.call("ttk::combobox::PopdownWindow", str(combo))
    root.tk.call("ttk::combobox::ConfigureListbox", str(combo))
    scrollbar = f"{popup}.f.sb"
    assert not root.tk.call("winfo", "manager", scrollbar)
    from model_hints import DESCRIPTIONS
    from app import load_settings
    from language import translate
    last_method = tuple(app.method_labels.values())[-1]
    assert set(METHODS) <= set(DESCRIPTIONS)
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
        assert app.methods() == ("purephoto",)
        root.deiconify()
        root.update()
        root.tk.call("ttk::combobox::Post", str(combo))
        listing = f"{popup}.f.l"
        assert not int(root.tk.call("winfo", "ismapped", scrollbar))
        root.update()
        bounds = root.tk.call(listing, "bbox", "end")
        assert len(bounds) == 4, bounds
        root.tk.call("event", "generate", listing, "<Motion>", "-x", 5, "-y", int(bounds[1]) + 2)
        deadline = monotonic() + 3
        while app.model_hints.window is None and monotonic() < deadline:
            root.update()
            sleep(0.03)
        assert app.model_hints.key == last_method
        tip, = app.model_hints.window.winfo_children()
        assert tip.cget("text") == DESCRIPTIONS[last_method][int(code == "en")]
        root.tk.call("ttk::combobox::Unpost", str(combo))
        root.update()
        assert app.model_hints.window is None
    from fractions import Fraction
    from types import SimpleNamespace
    from unittest.mock import patch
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


    turbo = internal / "flashvsr-plus"
    if turbo.is_dir():
        subprocess.run([str(turbo / "runtime" / "python.exe"), "-E", "-s", "-X", "utf8",
                        "-m", "inference.run_stream", "--help"], cwd=turbo, check=True)
        subprocess.run([str(python), "-I", str(ROOT / "tests" / "windows_flashvsr_export.py"),
                        str(internal)], cwd=application, check=True)
        turbo_python = turbo / "runtime" / "python.exe"
        subprocess.run([str(turbo_python), "-E", "-s", "-X", "utf8", "-c", """
import torch
from flashvsr_attn import stream_block_sparse_attention
from inference.output import IncrementalVideoWriter
from inference.request import InferenceResult
from inference.presets import stream_config_for_mode

assert torch.__version__ == "2.7.1+cu128"
assert callable(stream_block_sparse_attention)
assert InferenceResult(None, None, 2, 24).frames == 2
preset = stream_config_for_mode("turbo", hardware_profile="generic")
assert preset.is_hybrid_sliding and preset.decoder.kind == "tiny"
writer = IncrementalVideoWriter("rgb-test.mp4", 24)
try:
    pixels = torch.zeros((1, 3, 2, 128, 128))
    pixels[:, 0] = 1.0
    pixels[:, 2] = -1.0
    writer.append(pixels)
finally:
    writer.close()
result = writer.verify()
assert result["frames"] == 2 and result["first_frame_color_mae"] <= 1, result
print("Packed Turbo runtime, preset and lossless RGB writer verified.")
"""], cwd=turbo, check=True)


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
        includes_turbo = TURBO_STAGE.is_dir()
        if includes_turbo:
            TURBO_STAGE.replace(internal / "flashvsr-plus")
        bundle_models(internal)
        bundle_ffmpeg(internal)
        bundle_python(internal / "runtime" / "python")
        subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm",
                        "--onedir", "--windowed", "--noupx", "--name", "Scalerina",
                        "--icon", str(ROOT / "src/assets/scalerina.ico"),
                        "--collect-data", "customtkinter",
                        "--distpath", str(stage / "frozen"), "--workpath", str(stage / "work"),
                        "--specpath", str(stage), str(ROOT / "src/app.py")], check=True)
        shutil.copytree(stage / "frozen/Scalerina", app, dirs_exist_ok=True)
        import importlib.metadata
        dist = importlib.metadata.distribution("PyInstaller")
        license_file = next(f for f in dist.files if f.name == "COPYING.txt")
        shutil.copy2(dist.locate_file(license_file), internal / "licenses/PyInstaller-COPYING.txt")
        for name in ("README_DE.md", "README_EN.md"):
            shutil.copy2(ROOT / "docs" / "portable" / name, app / name)
        if includes_turbo:
            guides = {
                "README_DE.md": (
                    "\n## FlashVSR+ Turbo testen\n\n"
                    "Wähle **NVIDIA → FlashVSR+ Turbo (CUDA)** und starte den Export. "
                    "Beim ersten Export lädt Scalerina rund 7 GB geprüfte Modellgewichte nach "
                    "`models/flashvsr-plus`. Für den ersten Vergleich genügt ein kurzer Ausschnitt "
                    "mit kleiner Zielauflösung. FlashVSR+ Turbo benötigt eine BF16-fähige NVIDIA-GPU "
                    "und verwendet einen einzelnen KI-Durchlauf. Die erste Verarbeitung kann durch "
                    "die Triton-Kompilierung länger dauern.\n"
                ),
                "README_EN.md": (
                    "\n## Testing FlashVSR+ Turbo\n\n"
                    "Select **NVIDIA → FlashVSR+ Turbo (CUDA)** and start an export. "
                    "On first export Scalerina downloads about 7 GB of verified model weights to "
                    "`models/flashvsr-plus`. Start with a short excerpt and a small target size. "
                    "FlashVSR+ Turbo requires a BF16-capable NVIDIA GPU and uses one AI pass. "
                    "The initial run may take longer while Triton compiles its kernels.\n"
                ),
            }
            for name, text in guides.items():
                with (app / name).open("a", encoding="utf-8") as handle:
                    handle.write(text)
            archive = DIST / (TURBO_ARCHIVE + ".zip")
            with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=1) as zipped:
                for path in app.rglob("*"):
                    if path.is_file():
                        zipped.write(path, path.relative_to(stage))
        else:
            archive = Path(shutil.make_archive(str(DIST / ARCHIVE), "zip", stage, app.name))
    with TemporaryDirectory(prefix="Scalerina ZIP Test ", dir=ROOT / "build") as folder:
        verify_archive(archive, Path(folder))
    print(f"{archive.name} | {archive.stat().st_size} bytes | SHA-256 {sha256(archive)}")


if __name__ == "__main__":
    main()
