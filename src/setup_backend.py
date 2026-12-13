"""Automatic, app-local preparation for the selected video processing methods."""
from dataclasses import dataclass, field
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import tempfile
import time
from urllib.error import URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request
from zipfile import ZipFile

from download_https import open_download
from onnx_backends import WHEELS, runtime_path
from cuda_runtime import INDEX, TORCH, TRITON, model_environment_ready, model_python, shared_python
import flashvsr_setup
import recavsr_setup
from engine import (APP_DIR, LOG, MODELS, NVENC_DIR, NVENC_EXE, NVENC_ONNX_DIR, ROOT,
                    Cancelled, JobError, capture, check_cancel, file_sha256, run_logged_process)
from workflows import (ANISD_MODEL, CLEARREALITY_MODEL,
                       FLASHVSR_RUNTIME, FLASHVSR_TURBO, GPU_DEVICE, LANCZOS,
                       LIVEACTION_MODEL, LSDIR_COMPACT_MODEL, METHODS, NERVE_MODEL,
                       NOMOS_MODEL, NOMOS_MULTIJPG_LDL_MODEL, NOMOS_MULTIJPG_MODEL,
                       NOMOS_STRONG_MODEL, NOMOS_UNI_MODEL,
                       NVENC_ONNX_TWO_PASS_MODELS, OPENPROTEUS_MODEL, PULSE_FAST_MODEL,
                       PUREPHOTO_MODEL, REAL_GENERAL_MODEL, REAL_WDN_MODEL, REMASTER_DRUNET_MODEL,
                       RGB_MAX_DENOISE_MODEL, SPANKENDATA_MODEL)
from video_diffusion_config import FASTVR_FILES, RECAVSR, VIDEO_MODELS, video_model_paths, video_worker_command

DOWNLOADS = APP_DIR / "downloads"
NVENC_ARCHIVE = "NVEncC_9.41_x64.7z"
NVENC_URL = "https://github.com/rigaya/NVEnc/releases/download/9.41/" + NVENC_ARCHIVE
NVENC_SHA = "718ce2084d45e56706149bb9cf5d96a5ea697c4c5f75a2f256ebf79918259da2"
NVENC_SIZE = 284319314
NVENC_ONNX_ARCHIVE = "nvenc_vpp_onnx_dlls_20260627.7z"
NVENC_ONNX_URL = "https://github.com/rigaya/HWEnc-onnx-models/releases/download/20260627/" + NVENC_ONNX_ARCHIVE
NVENC_ONNX_SHA = "ebdfdc855c45e9bee070fa0a79c9240f5477f5dc3bc94e4730dfb7cd4065b144"
NVENC_ONNX_SIZE = 1872359145
RELEASE_API = {
    NVENC_URL: "https://api.github.com/repos/rigaya/NVEnc/releases/assets/747430281",
    NVENC_ONNX_URL: "https://api.github.com/repos/rigaya/HWEnc-onnx-models/releases/assets/459483306",
}
NVENC_FILES = (NVENC_EXE,)
NVENC_ONNX_FILES = (NVENC_EXE, "onnxruntime.dll", "onnxruntime_providers_cuda.dll",
                    "onnxruntime_providers_shared.dll", "onnxruntime_providers_tensorrt.dll",
                    "nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll",
                    "cudnn64_9.dll", "cudart64_12.dll", "cublas64_12.dll")


@dataclass(frozen=True)
class Weight:
    path: str
    size: int
    sha256: str


ONNX_WEIGHTS = {
    "liveaction": Weight(LIVEACTION_MODEL, 1654748,
                       "bfa72f3c6347076aed140d0836cee30c27ea434c047beeaf9466469483836ecc"),
    "clearreality": Weight(CLEARREALITY_MODEL, 1904717,
                       "58381c8df79457670dbb286d36921a044c506eacfe8826bbb6aefc644826f91a"),
    # Original ONNX release, including the author's RGB output clamp.
    "purephoto": Weight(PUREPHOTO_MODEL, 1717409,
                       "c682871242f6b95775a824b6d17515ca0edf2768bed3c462e5daf093d91787d1"),
    "spankendata": Weight(SPANKENDATA_MODEL, 1718947,
                         "7478c40953a5902efd785ef1fe8e07a8bb7e7ee9b1977273550813ceefae6348"),
    # Use the bundled export of the original FP32 checkpoint. The public
    # "fp32" ONNX variant contains weights rounded to half precision.
    "nomos": Weight(NOMOS_MODEL, 1718944,
                 "3e09f0b53df275d4f422fef95ea8c9f8379cd0e32ad1cd786798d95904553bac"),
    "nomos_strong": Weight(NOMOS_STRONG_MODEL, 1718952,
                 "7e50aa41311aad9282bfd805b300aae783f173b9a4da4594498bb0c1f748efba"),
    "nomos_multijpg": Weight(NOMOS_MULTIJPG_MODEL, 1717340,
                           "d25d888b3e2cb57eb6172c0f460d9c3ab069b3758e34486e7656ed253aad27b2"),
    "nomos_multijpg_ldl": Weight(NOMOS_MULTIJPG_LDL_MODEL, 1654986,
                               "8512ad542206642598cb41e3d2116d678a84e2f1a6793a360ad724b011316fe4"),
    "anisd": Weight(ANISD_MODEL, 1656320,
                 "ccc3a73794c7f470d6103d1ad0a028db8433040ce94fae4300894e5aa6772d9a"),
    "nomos_uni": Weight(NOMOS_UNI_MODEL, 2409826,
                 "30de4df0bf5a8f3c342775209da7918baa4c41e95838107e764ca7a5c0fce1d4"),
    "lsdir_c3": Weight(LSDIR_COMPACT_MODEL, 2492916,
                 "1a1aff99fd02dbce6c93918fcd282cc5f4b753407b2f93bb93b0c2d13e9778de"),
    "real_general": Weight(REAL_GENERAL_MODEL, 4866436,
                 "c660bdab673d0f964be76086d3cecf4f2a4f1adcc08c54ccd6d1cbe1b8a3c87e"),
    "real_wdn": Weight(REAL_WDN_MODEL, 4866436,
                 "acf4ddb446cd38b93ad840cc52a4ec3782edf98dc9d6423d108663d05097b4f5"),
    "pulse_fast": Weight(PULSE_FAST_MODEL, 615172,
                         "66c8905a7671901623a1f74333a259c39e4b6238069b1fc2c64036672d8421fc"),
    "nerve": Weight(NERVE_MODEL, 7228477,
                    "cb2513d504cdec4694d82c8a226609f75b684963d5f44b1a482987fa987fcdb2"),
    "openproteus": Weight(OPENPROTEUS_MODEL, 2411181,
                 "4728bb514e68e1df0837542001d8af2c7adc9a3c147f319d98ebeacbbf102dd4"),
    "remaster_drunet": Weight(REMASTER_DRUNET_MODEL, 4269420,
                            "3f637f5c964a2b91ce7ec538d2a0274dc05a11093d4e035ba3c8df642b2f81d8"),
    "rgb_max_denoise": Weight(RGB_MAX_DENOISE_MODEL, 609180,
                             "090f7a2f9c8cc5935864b258af4560fca26232564ebd6de0169273197cf38ffb"),
}


ONNX_TWO_PASS_WEIGHTS = {
    "liveaction": Weight(NVENC_ONNX_TWO_PASS_MODELS["liveaction"], 1665492,
                     "95677dea938a768f1b1533b4210265e11a679b76af4e018d00179174a9b966e6"),
    "clearreality": Weight(NVENC_ONNX_TWO_PASS_MODELS["clearreality"], 2076960,
                     "de11d98301e1e3b1a236ec2453d1f0c3a7356fa560b05e85d970c9c0a6efa8e2"),
    "purephoto": Weight(NVENC_ONNX_TWO_PASS_MODELS["purephoto"], 1728354,
                     "7976192081ae8e05e4fb1302d404f029e6eeb4b37ed0efc4de0f9e046b773ffb"),
    "nomos": Weight(NVENC_ONNX_TWO_PASS_MODELS["nomos"], 1734552,
                     "ecad047c13f5f7cc15c6a2b81dc25983a18956260db0495b40a79ea881265ca8"),
    "nomos_strong": Weight(NVENC_ONNX_TWO_PASS_MODELS["nomos_strong"], 1734559,
                     "14ff86c9daf2a432b9283e132c92dceaa1279154d307281218a065ce40410283"),
    "nomos_multijpg": Weight(NVENC_ONNX_TWO_PASS_MODELS["nomos_multijpg"], 1732777,
                           "7b364e7715212cf2d778b599702a769355b92e00147dac602ab391435f18c39c"),
    "nomos_multijpg_ldl": Weight(NVENC_ONNX_TWO_PASS_MODELS["nomos_multijpg_ldl"], 1670423,
                               "75f1f3fc09eaac18a8c2401eb0a2e03e6bb7f612566ec7826adcbcfce0218c5d"),
    "anisd": Weight(NVENC_ONNX_TWO_PASS_MODELS["anisd"], 1671731,
                     "f3c23b5f397943ff7253027faad27084b21b93d05a9df6ba4b98ef66313a72ba"),
    "nomos_uni": Weight(NVENC_ONNX_TWO_PASS_MODELS["nomos_uni"], 2418373,
                     "1c83d2de682ddc46706cd4451a81e1af0a6bc2d754da6a908c77df9ef958f19d"),
    "lsdir_c3": Weight(NVENC_ONNX_TWO_PASS_MODELS["lsdir_c3"], 2501463,
                     "0ee39ac6a60f5873f7c2f985823fa44e98836ab65beb89d6aff7fdc6cb06421a"),
    "real_general": Weight(NVENC_ONNX_TWO_PASS_MODELS["real_general"], 4881899,
                     "cfdb78fb63abce9ef0697def0186431580f74faf61b4ef5cc71f81f9cd86dd29"),
    "real_wdn": Weight(NVENC_ONNX_TWO_PASS_MODELS["real_wdn"], 4881895,
                     "086f010c09c502ec3cf7484d4e996b951e056fddb30cc572dcd51ee30903b630"),
    "openproteus": Weight(NVENC_ONNX_TWO_PASS_MODELS["openproteus"], 2420775,
                     "1f68a3a437fc7da3090c0e1ec0d2a01d1f403e7d37bc0e4f8814a0083a8b5a91"),
}


def valid_size(path, size):
    return path.is_file() and path.stat().st_size == size


def hash_matches(path, expected, cancel):
    return file_sha256(path, cancel) == expected


def format_download_size(size):
    if size < 1000:
        return f"{size} Byte"
    if size < 1e6:
        return f"{size / 1e3:.1f} kB"
    return f"{size / 1e6:.1f} MB" if size < 1e9 else f"{size / 1e9:.1f} GB"


def download_progress(name, written, total, update):
    amount = format_download_size(written)
    percentage = ""
    if total:
        amount += f" / {format_download_size(total)}"
        percentage = f" · {min(written * 100 // total, 100)} %"
    update(written, total, f"{name} · {amount} geladen{percentage}")


def receive(url, partial, size, cancel, update, use_asset_api, *, allow_text=False):
    offset = partial.stat().st_size if partial.is_file() else 0
    headers = {"User-Agent": "Scalerina/0.1", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    if use_asset_api:
        headers["Accept"] = "application/octet-stream"
        headers["Cache-Control"] = "no-cache"
        url = f"{RELEASE_API[url]}?video={time.time_ns()}"
    with open_download(Request(url, headers=headers), timeout=30) as response:
        status = response.getcode()
        content_type = response.headers.get_content_type()
        if not allow_text and (content_type.startswith("text/") or content_type == "application/json"):
            raise OSError(f"Der Server liefert {content_type} anstelle der erwarteten Datei.")
        declared = response.headers.get("Content-Length")
        if status == 206:
            value = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
            if not match:
                raise OSError("Der Server liefert einen ungültigen Downloadbereich.")
            first, last, total = map(int, match.groups())
            if not (first == offset <= last < total and (size is None or total == size)):
                raise OSError("Der Server hat den angeforderten Downloadbereich nicht bestätigt.")
            written, end = first, last + 1
        elif status in (200, None):
            written = 0
            total = size
            if total is None and declared is not None and declared.isdecimal():
                total = int(declared)
            end = total
        else:
            raise OSError(f"Unerwarteter HTTP-Status {status}.")
        if declared is not None and end is not None and declared != str(end - written):
            raise OSError("Der Server meldet eine abweichende Dateigröße.")

        name = partial.name.removesuffix(".download")
        tick = 0.0
        with partial.open("ab" if written else "wb") as out:
            while True:
                check_cancel(cancel)
                block = response.read(1024 * 1024)
                if not block:
                    break
                if end is not None and written + len(block) > end:
                    raise OSError("Der Download ist größer als erwartet.")
                out.write(block)
                written += len(block)
                now = time.monotonic()
                if now - tick >= 0.2:
                    download_progress(name, written, total, update)
                    tick = now
    if end is not None and written != end:
        raise OSError("Der Download ist unvollständig.")
    download_progress(name, written, total, update)
    return written, total


def download(url, dest, expected, cancel, update, size=None, *, allow_text=False):
    check_cancel(cancel)
    if dest.is_file() and (size is None or valid_size(dest, size)):
        update(None, None, f"{dest.name} wird geprüft …")
        if hash_matches(dest, expected, cancel):
            return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".download")
    for attempt in range(3):
        if size and partial.is_file() and partial.stat().st_size >= size:
            if valid_size(partial, size) and hash_matches(partial, expected, cancel):
                check_cancel(cancel)
                partial.replace(dest)
                return
            partial.unlink()
        update(None, None, f"{dest.name} wird geladen …")
        try:
            while True:
                check_cancel(cancel)
                written, size = receive(url, partial, size, cancel, update, url in RELEASE_API and attempt == 1,
                                        allow_text=allow_text)
                if size is None or written == size:
                    break
            update(None, None, f"{dest.name} wird geprüft …")
            if not hash_matches(partial, expected, cancel):
                partial.unlink()
                raise OSError("Die SHA-256-Prüfsumme stimmt nicht.")
        except (OSError, http.client.HTTPException) as exc:
            if getattr(exc, "code", None) == 416 and partial.is_file():
                if hash_matches(partial, expected, cancel):
                    check_cancel(cancel)
                    partial.replace(dest)
                    return
                partial.unlink()
            LOG.warning("Download %s · Versuch %s · %s", dest.name, attempt + 1, exc)
            reason = exc.reason if isinstance(exc, URLError) else exc
            tls_error = isinstance(reason, ssl.SSLCertVerificationError)
            if tls_error and url not in RELEASE_API:
                raise JobError(f"Windows konnte das Download-Zertifikat für {dest.name} nicht prüfen.") from exc
            if attempt == 2:
                message = "Windows konnte das Download-Zertifikat nicht prüfen." if tls_error else str(exc)
                raise JobError(f"{dest.name} · {message}") from exc
            update(None, None, f"Download wird erneut versucht ({attempt + 2}/3) …")
            cancel.wait(0.8)
            check_cancel(cancel)
        else:
            check_cancel(cancel)
            partial.replace(dest)
            return


def tar_command():
    if os.name == "nt":
        command = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
        if command.is_file():
            return str(command)
        raise JobError("Windows stellt tar.exe für die portable Einrichtung nicht bereit.")
    command = shutil.which("bsdtar")
    if command:
        return command
    raise JobError("bsdtar fehlt.")


def nvenc_ready(folder, required):
    return all((folder / name).is_file() for name in required)


def unpack_nvenc(destination, required, archive, cancel, *, base=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nvenc-", dir=destination.parent) as directory:
        stage = Path(directory) / destination.name
        stage.mkdir()
        capture([tar_command(), "-xf", str(archive), "-C", str(stage)], cancel)
        if base is not None:
            # The Windows ONNX loader looks beside the executable. Keep this
            # bundle separate to retain the ONNX runtime's matching CUDA DLLs.
            for source in (base / NVENC_EXE, *base.glob("*.dll")):
                check_cancel(cancel)
                target = stage / source.name
                if target.exists():
                    continue
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copy2(source, target)
        if not nvenc_ready(stage, required):
            raise JobError(f"Im NVEncC-Archiv fehlen Laufzeitdateien: {archive.name}.")
        check_cancel(cancel)
        if nvenc_ready(destination, required):
            return
        backup = Path(directory) / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            stage.rename(destination)
        except OSError:
            if backup.exists() and not destination.exists():
                backup.rename(destination)
            raise


def install_nvenc(cancel, update):
    if nvenc_ready(NVENC_DIR, NVENC_FILES):
        return
    archive = DOWNLOADS / NVENC_ARCHIVE
    download(NVENC_URL, archive, NVENC_SHA, cancel, update, NVENC_SIZE)
    update(None, None, "NVEncC wird eingerichtet …")
    unpack_nvenc(NVENC_DIR, NVENC_FILES, archive, cancel)
    archive.unlink(missing_ok=True)


def restore_older_bundled_model(source, weight, model, cancel, update):
    check_cancel(cancel)
    update(None, None, f"{weight.path} wird eingerichtet …")
    model.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".model-", dir=model.parent) as directory:
        stage = Path(directory) / weight.path
        shutil.copyfile(source, stage)
        if not valid_size(stage, weight.size) or not hash_matches(stage, weight.sha256, cancel):
            raise JobError(f"Die Prüfsumme des mitgelieferten Modells {weight.path} stimmt nicht.")
        check_cancel(cancel)
        stage.replace(model)


def install_onnx_model(weight, cancel, update):
    model = MODELS / "onnx" / weight.path
    if valid_size(model, weight.size) and hash_matches(model, weight.sha256, cancel):
        return
    # Earlier portable packages kept their original models in _internal.
    older_copy = ROOT / "bundled_models" / weight.path
    if older_copy.is_file():
        restore_older_bundled_model(older_copy, weight, model, cancel, update)
    elif model.is_file():
        raise JobError(f"Die Prüfsumme des mitgelieferten Modells {weight.path} stimmt nicht.")
    else:
        raise JobError(f"Das mitgelieferte Modell {weight.path} fehlt. Die ZIP bitte vollständig entpacken.")


def install_nvenc_onnx(cancel, update):
    if nvenc_ready(NVENC_ONNX_DIR, NVENC_ONNX_FILES):
        return
    archive = DOWNLOADS / NVENC_ONNX_ARCHIVE
    download(NVENC_ONNX_URL, archive, NVENC_ONNX_SHA, cancel, update, NVENC_ONNX_SIZE)
    update(None, None, "NVEncC · ONNX- und TensorRT-Laufzeit wird eingerichtet …")
    unpack_nvenc(NVENC_ONNX_DIR, NVENC_ONNX_FILES, archive, cancel, base=NVENC_DIR)
    archive.unlink(missing_ok=True)


def flashvsr_weight_manifest():
    packaged = ROOT / "flashvsr_weights.json"
    path = packaged if packaged.is_file() else FLASHVSR_RUNTIME / "weights.json"
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ModelFile:
    url: str
    path: Path
    digest: str
    size: int

    def signature(self):
        stat = self.path.stat()
        return [self.digest, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]

    def marker(self):
        return self.path.with_name(self.path.name + ".verified.json")

    def remember(self):
        try:
            self.marker().write_text(json.dumps(self.signature()), encoding="ascii")
        except OSError:
            pass

    def ready(self, cancel, update):
        if not valid_size(self.path, self.size):
            return False
        try:
            if json.loads(self.marker().read_text(encoding="ascii")) == self.signature():
                return True
        except (OSError, ValueError):
            pass
        update(None, None, f"{self.path.name} wird geprüft …")
        if hash_matches(self.path, self.digest, cancel):
            self.remember()
            return True
        return False

    def fetch(self, cancel, update):
        options = {"allow_text": True} if self.path.name == "LICENSE" else {}
        download(self.url, self.path, self.digest, cancel, update, self.size, **options)
        self.remember()


def model_files(method):
    if method == FLASHVSR_TURBO:
        manifest = flashvsr_weight_manifest()
        base = f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['revision']}/"
        for item in manifest["files"]:
            yield ModelFile(base + item["path"], MODELS / "flashvsr-plus" / item["path"],
                            item["sha256"], item["size"])
    elif method in VIDEO_MODELS:
        config = VIDEO_MODELS[method]
        _, _, weights = video_model_paths(APP_DIR, method)
        if method == RECAVSR:
            for name, remote, size, digest in recavsr_setup.WEIGHTS:
                yield ModelFile("https://huggingface.co/" + remote, weights / name, digest, size)
        else:
            base = f"https://huggingface.co/{config.weights}/resolve/{config.revision}/"
            for name, size, digest in FASTVR_FILES:
                yield ModelFile(base + name, weights / name, digest, size)


def flashvsr_runtime_ready():
    return (model_environment_ready(FLASHVSR_RUNTIME / "runtime", shared_python(APP_DIR))
            and (FLASHVSR_RUNTIME / "inference" / "output.py").is_file())


def install_flashvsr_runtime(cancel, update):
    if flashvsr_runtime_ready():
        return
    name = METHODS[FLASHVSR_TURBO].name.removesuffix(" (CUDA)")
    with tempfile.TemporaryDirectory(prefix=".fv-", dir=FLASHVSR_RUNTIME.parent) as folder:
        folder = Path(folder)
        stage = folder / "package"
        stage.mkdir()
        install_model_packages(stage / "runtime", flashvsr_setup.PACKAGES, name, cancel, update)
        archive = folder / "flashvsr-source.zip"
        update(None, None, f"{name} · Modellcode wird geladen …")
        download(flashvsr_setup.SOURCE_URL, archive, flashvsr_setup.SOURCE_SHA256, cancel, update,
                 flashvsr_setup.SOURCE_SIZE)
        update(None, None, f"{name} · Modellcode wird entpackt …")
        with ZipFile(archive) as package:
            package.extractall(folder)
        flashvsr_setup.arrange_sources(folder, stage)
        update(None, None, f"{name} · Laufzeit wird geprüft …")
        worker = ROOT / "flashvsr_inference.py"
        capture([str(model_python(stage / "runtime")), "-I", str(worker), str(stage), "--check-runtime"], cancel)
        (stage / "runtime" / "ready").touch()
        check_cancel(cancel)
        if FLASHVSR_RUNTIME.exists():
            FLASHVSR_RUNTIME.rename(folder / "previous")
        try:
            stage.rename(FLASHVSR_RUNTIME)
        except OSError:
            backup = folder / "previous"
            if backup.exists():
                backup.rename(FLASHVSR_RUNTIME)
            raise


def install_flashvsr_turbo(files, cancel, update):
    install_flashvsr_runtime(cancel, update)
    python = model_python(FLASHVSR_RUNTIME / "runtime")
    update(None, None, "FlashVSR+ Turbo wird eingerichtet …")
    status = capture([str(python), "-I", "-c", """
import torch

if not torch.cuda.is_available():
    print("no_cuda")
elif not torch.cuda.is_bf16_supported(including_emulation=False):
    print("no_bf16")
else:
    print("ready")
"""], cancel).decode("ascii").strip()
    if status == "no_cuda":
        raise JobError("FlashVSR+ Turbo benötigt eine CUDA-fähige NVIDIA-GPU und einen aktuellen NVIDIA-Treiber.")
    if status != "ready":
        raise JobError("FlashVSR+ Turbo benötigt eine GPU mit BF16-Unterstützung.")
    result = capture([str(python), "-I", str(ROOT / "flashvsr_inference.py"), str(FLASHVSR_RUNTIME),
                      "--check-kernel"], cancel)
    LOG.info("%s", result.decode("utf-8").strip())
    for file in files:
        file.fetch(cancel, update)


def run_setup_command(args, cancel, on_line):
    def report(line):
        value = line.decode("utf-8", errors="replace").strip()
        if not value:
            return
        on_line(value)
        if not value.startswith(("Progress ", "scalerina_download=")):
            LOG.debug("%s", value)

    with tempfile.TemporaryDirectory(prefix="scalerina-setup-") as folder:
        run_logged_process(args, cancel, Path(folder) / "setup.log", report)


def install_video_packages(pip, index, packages, name, step, cancel, update):
    update(None, None, f"{name} · {step}")
    package = ""
    downloading = False

    def on_line(line):
        nonlocal package, downloading
        if line.startswith("Downloading "):
            url = line.split()[1]
            package = unquote(urlsplit(url).path.rsplit("/", 1)[-1]).removesuffix(".metadata")
            downloading = True
            update(None, None, f"{name} · {package} wird geladen …")
        elif downloading and (match := re.fullmatch(r"Progress (\d+) of (\d+)", line)):
            written, total = map(int, match.groups())
            download_progress(f"{name} · {package}", written, total or None, update)
        elif line.startswith(("Installing collected packages:", "Installing build dependencies")):
            downloading = False
            update(None, None, f"{name} · Pakete werden installiert …")

    run_setup_command([*pip, "--index-url", index, *packages], cancel, on_line)


def prepare_video_python(python, name, cancel, update):
    bundled = ROOT / "runtime" / "python"
    if not (bundled / "python.exe").is_file():
        bundled = APP_DIR / "_internal" / "runtime" / "python"
    if not (bundled / "python.exe").is_file():
        raise JobError("Die mitgelieferte Python-Laufzeit fehlt.")
    update(None, None, f"{name} · Python-Laufzeit wird vorbereitet …")
    shutil.copytree(bundled, python.parent, ignore=shutil.ignore_patterns("site-packages", "__pycache__"))
    update(None, None, f"{name} · Paketinstallation wird vorbereitet …")
    capture([str(python), "-I", "-m", "ensurepip"], cancel)
    return [str(python), "-I", "-u", "-X", "utf8", "-m", "pip", "--isolated", "install",
            "--only-binary=:all:", "--no-cache-dir", "--disable-pip-version-check", "--progress-bar", "raw"]


def shared_runtime_ready():
    python = shared_python(APP_DIR)
    return python.is_file() and (python.parent / "ready").is_file()


def install_shared_runtime(cancel, update):
    python = shared_python(APP_DIR)
    if shared_runtime_ready():
        return python
    python.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".torch-", dir=python.parent.parent) as folder:
        stage = Path(folder) / "base"
        staged_python = stage / python.name
        name = "PyTorch · CUDA 13.2"
        pip = prepare_video_python(staged_python, name, cancel, update)
        install_video_packages(pip, INDEX, TORCH, name, "PyTorch mit CUDA wird geladen …", cancel, update)
        capture([str(staged_python), "-I", "-c",
                 "import torch, torchvision; assert torch.version.cuda == '13.2'"], cancel)
        (stage / "ready").touch()
        check_cancel(cancel)
        try:
            stage.rename(python.parent)
        except OSError:
            if not shared_runtime_ready():
                raise
    return python


def install_model_packages(environment, packages, name, cancel, update):
    python = install_shared_runtime(cancel, update)
    if TRITON in packages:
        marker = python.parent / (TRITON.replace("==", "-") + ".ready")
        if not marker.is_file():
            pip = [str(python), "-I", "-u", "-X", "utf8", "-m", "pip", "--isolated", "install",
                   "--only-binary=:all:", "--no-cache-dir", "--disable-pip-version-check", "--progress-bar", "raw"]
            install_video_packages(pip, "https://pypi.org/simple", (TRITON,), "Triton",
                                   "Weitere Python-Pakete werden geladen …", cancel, update)
            capture([str(python), "-I", "-c",
                     "import triton; from importlib.metadata import version; "
                     f"assert version('triton-windows') == {TRITON.split('==')[1]!r}"], cancel)
            marker.touch()
        packages = tuple(package for package in packages if package != TRITON)
    capture([str(python), "-I", "-m", "venv", "--without-pip", "--system-site-packages", str(environment)], cancel)
    constraints = environment / "torch-constraints.txt"
    constraints.write_text("\n".join((*TORCH, TRITON)) + "\n", encoding="ascii")
    pip = [str(python), "-I", "-u", "-X", "utf8", "-m", "pip", "--isolated", "--python", str(environment),
           "install", "--only-binary=:all:", "--no-cache-dir", "--disable-pip-version-check", "--progress-bar", "raw",
           "--constraint", str(constraints)]
    install_video_packages(pip, "https://pypi.org/simple", packages, name,
                           "Weitere Python-Pakete werden geladen …", cancel, update)


def install_recavsr_sources(source, cancel, update):
    for folder, (repo, revision, digest, size, members) in zip(("engine", "comfy"), recavsr_setup.ARCHIVES):
        archive = source.parent / f"{folder}-source.zip"
        url = f"https://codeload.github.com/{repo}/zip/{revision}"
        download(url, archive, digest, cancel, update, size)
        update(None, None, "ReCaVSR INT8 · Modellcode wird entpackt …")
        recavsr_setup.unpack_runtime(archive, source / folder, members, lambda: check_cancel(cancel))
        archive.unlink()


def install_video_model(method, files, cancel, update):
    config = VIDEO_MODELS[method]
    runtime, source, _ = video_model_paths(APP_DIR, method)
    name = METHODS[method].name.removesuffix(" (CUDA)")
    environment = runtime / "python"
    new_environment = not model_environment_ready(environment, shared_python(APP_DIR))
    if new_environment:
        if runtime.exists():
            shutil.rmtree(runtime)
        runtime.mkdir(parents=True)
        try:
            install_model_packages(environment, config.requirements, name, cancel, update)
            if method == RECAVSR:
                install_recavsr_sources(source, cancel, update)
            else:
                archive = runtime / f"{name}-source.zip"
                url = f"https://codeload.github.com/{config.source}/zip/{config.commit}"
                update(None, None, f"{name} · Modellcode wird geladen …")
                receive(url, archive, None, cancel, update, False)
                update(None, None, f"{name} · Modellcode wird entpackt …")
                with ZipFile(archive) as package:
                    package.extractall(runtime)
                archive.unlink()
                if not source.is_dir():
                    raise JobError("Im Upstream-Archiv fehlt der Modellcode.")
            update(None, None, f"{name} · Laufzeit wird geprüft …")
            capture(video_worker_command(APP_DIR, ROOT, method, "check"), cancel)
            check_cancel(cancel)
            (environment / "ready").touch()
        except BaseException:
            shutil.rmtree(runtime, ignore_errors=True)
            raise

    if method == RECAVSR and files and not new_environment:
        update(None, None, f"{name} · Laufzeit wird geprüft …")
        capture(video_worker_command(APP_DIR, ROOT, method, "check"), cancel)
    for file in files:
        file.fetch(cancel, update)


def remaining_bytes(path, size):
    try:
        partial = path.with_name(path.name + ".download").stat().st_size
    except FileNotFoundError:
        partial = 0
    return size - partial if 0 <= partial < size else size


def runtime_downloads(method, device):
    if device == GPU_DEVICE and (method == FLASHVSR_TURBO or method in VIDEO_MODELS):
        if not shared_runtime_ready():
            yield "PyTorch · CUDA 13.2", None
        if method == FLASHVSR_TURBO:
            ready = flashvsr_runtime_ready()
        else:
            runtime, _, _ = video_model_paths(APP_DIR, method)
            ready = model_environment_ready(runtime / "python", shared_python(APP_DIR))
        if not ready:
            yield f"{METHODS[method].name} · Python-Pakete und Modellcode", None
    if method in ONNX_WEIGHTS:
        if device == GPU_DEVICE:
            if not nvenc_ready(NVENC_DIR, NVENC_FILES):
                yield "NVEncC", remaining_bytes(DOWNLOADS / NVENC_ARCHIVE, NVENC_SIZE)
            if not nvenc_ready(NVENC_ONNX_DIR, NVENC_ONNX_FILES):
                yield "ONNX- und TensorRT-Laufzeit", remaining_bytes(DOWNLOADS / NVENC_ONNX_ARCHIVE, NVENC_ONNX_SIZE)
        elif device in WHEELS and not (runtime_path(ROOT, device) / "ready").is_file():
            yield f"ONNX Runtime · {device}", None


@dataclass
class SetupPlan:
    files: dict
    downloads: dict
    runtimes: dict = field(default_factory=dict)


def setup_plan(methods, device, cancel, update, *, sizes_only=False):
    """Use sizes only for the selection dialog. Provisioning checks integrity."""
    def present(file):
        return valid_size(file.path, file.size) if sizes_only else file.ready(cancel, update)

    files, downloads, runtimes = {}, {}, {}
    for method in dict.fromkeys(methods):
        check_cancel(cancel)
        if device != GPU_DEVICE and (method == FLASHVSR_TURBO or method in VIDEO_MODELS):
            raise JobError("Diese Videoverfahren benötigen eine NVIDIA-GPU.")
        runtime = dict(runtime_downloads(method, device))
        runtimes.update(runtime)
        downloads.update(runtime)
        pending = tuple(file for file in model_files(method) if not present(file))
        files[method] = pending
        for file in pending:
            downloads[f"{METHODS[method].name} · {file.path.name}"] = remaining_bytes(file.path, file.size)
    return SetupPlan(files, downloads, runtimes)


def install_onnx_backend(device, cancel, update):
    url, digest = WHEELS[device]
    target = runtime_path(ROOT, device)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".onnx-", dir=target.parent) as temp:
        wheel = DOWNLOADS / url.rsplit("/", 1)[-1]
        download(url, wheel, digest, cancel, update)
        stage = Path(temp) / "provider"
        with ZipFile(wheel) as package:
            for entry in package.infolist():
                check_cancel(cancel)
                package.extract(entry, stage)
        (stage / "ready").touch()
        check_cancel(cancel)
        try:
            stage.rename(target)
        except OSError:
            if not (target / "ready").is_file():
                raise
        wheel.unlink(missing_ok=True)


def provision(methods, cancel, update, *, approve_downloads, second_pass=False, device=GPU_DEVICE):
    plan = setup_plan(methods, device, cancel, update)
    check_cancel(cancel)
    if plan.downloads and not approve_downloads(tuple(plan.downloads.items())):
        cancel.set()
        raise Cancelled
    check_cancel(cancel)

    if device in WHEELS and f"ONNX Runtime · {device}" in plan.downloads:
        install_onnx_backend(device, cancel, update)

    for method in methods:
        if method == LANCZOS:
            continue
        if method == FLASHVSR_TURBO:
            install_flashvsr_turbo(plan.files[method], cancel, update)
            continue
        if method in VIDEO_MODELS:
            install_video_model(method, plan.files[method], cancel, update)
            continue
        weight = ONNX_WEIGHTS[method]
        if second_pass:
            weight = ONNX_TWO_PASS_WEIGHTS.get(method, weight)
        install_onnx_model(weight, cancel, update)
    if device == GPU_DEVICE and any(method in ONNX_WEIGHTS for method in methods):
        install_nvenc(cancel, update)
        install_nvenc_onnx(cancel, update)
