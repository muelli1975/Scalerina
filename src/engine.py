"""Local video exports with NVEncC or CPU ONNX Runtime and FFmpeg."""
from contextlib import ExitStack
from dataclasses import dataclass, replace
from errno import EACCES, ENOSYS, ENOTSUP, EPERM, EXDEV
from fractions import Fraction
from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from workflows import (CPU_DEVICE, FLASHVSR_RUNTIME, FLASHVSR_TURBO, GPU_DEVICE, LANCZOS, METHODS,
                       NVENC_ONNX_MODELS, NVENC_ONNX_TWO_PASS_MODELS, ONNX_RESIZE, model_name)
from framing import FrameGeometry, frame_geometry
from video_diffusion_config import VIDEO_MODELS, video_model_paths, video_worker_command

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT.parent if ROOT.name == "_internal" else ROOT
MODELS = APP_DIR / "models"
NVENC_DIR = APP_DIR / "backend" / "NVEncC-9.41"
NVENC_ONNX_DIR = APP_DIR / "backend" / "NVEncC-ONNX-20260627"
NVENC_EXE = "NVEncC64.exe"
# The x264 CRF values also identify the saved quality selections.
DEFAULT_QUALITY = 18
QUALITY_LEVELS = {"Sehr hoch": 18, "Hoch": 20, "Ausgewogen": 22, "Kompakt": 26}
# See the development notes for the published bitrate comparisons.
NVENC_QVBR_BY_CRF = {18: 22, 20: 24, 22: 26, 26: 30}
ONNX_MATRICES = {"bt709", "smpte170m", "bt470bg", "bt2020nc"}
WINDOWS = os.name == "nt"
NO_WINDOW = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
LOG = logging.getLogger("scalerina")
NVENC_PROGRESS = re.compile(rb"(?<![\d/])(\d+)(?:/\d+)? frames: \d+(?:[.,]\d+)? fps,")
FFMPEG_FRAMES = re.compile(rb"^frame=\s*(\d+)\r?$", re.MULTILINE)
TENSORRT_FALLBACK = b"TensorRT provider is unavailable; falling back to CUDA"


class JobError(RuntimeError):
    pass


class OnnxProviderError(JobError):
    pass


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Video:
    width: int
    height: int
    fps: Fraction
    duration: float | None
    stream_index: int
    audio: bool
    hdr: bool
    interlaced: bool
    native_frames: int | None = None
    matrix: str | None = None
    color_range: str | None = None
    geometry: FrameGeometry | None = None
    variable_fps: bool = False

    @property
    def fps_arg(self):
        return f"{self.fps.numerator}/{self.fps.denominator}"


@dataclass(frozen=True)
class ModelResult:
    method: str
    output: Path | None
    seconds: float
    error: str = ""
    log: Path | None = None


def tool(name):
    filename = name + (".exe" if WINDOWS else "")
    for directory in dict.fromkeys((APP_DIR, ROOT)):
        executable = directory / "tools" / filename
        if executable.is_file():
            return str(executable)
    path = None if (ROOT / "portable_preview.json").is_file() else shutil.which(name)
    if not path:
        raise JobError(f"{name} fehlt. Bitte die Programm-ZIP vollständig entpacken.")
    return path


def even(value):
    return max(2, 2 * round(value / 2))


def check_cancel(cancel):
    if cancel.is_set():
        raise Cancelled


def subprocess_error(args, error):
    if isinstance(error, bytes):
        error = error.decode("utf-8", errors="replace")
    LOG.error("%s: %s", args[0], error)
    return JobError(f"{Path(args[0]).stem}: {(error or '').strip()[-700:] or 'Fehler bei der Ausführung.'}")


def capture(args, cancel):
    LOG.debug("%r", args)
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          creationflags=NO_WINDOW, stdin=subprocess.DEVNULL) as process:
        try:
            while True:
                check_cancel(cancel)
                try:
                    out, err = process.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode:
                raise subprocess_error(args, err)
            return out
        except BaseException:
            if process.poll() is None:
                process.kill()
                process.communicate()
            raise


def variable_frame_timing(path, stream_index, cancel):
    packet_limit = 150
    data = json.loads(capture([
        tool("ffprobe"), "-v", "error", "-of", "json", "-select_streams", str(stream_index),
        "-read_intervals", f"%+#{packet_limit}", "-show_packets", "-show_entries", "packet=pts", "-i", str(path),
    ], cancel))
    packets = data.get("packets", ())
    ticks = sorted({int(packet["pts"]) for packet in packets if packet.get("pts") not in {None, "N/A"}})
    # At the end of a bounded read, B-frames may still be missing before the
    # last PTS. Ignore that boundary before comparing presentation intervals.
    if len(packets) == packet_limit:
        ticks = ticks[:-16]
    intervals = [end - start for start, end in zip(ticks, ticks[1:])]
    # Coarse stream time bases can round a constant frame interval by one tick.
    return bool(intervals) and max(intervals) - min(intervals) > 1


def probe(path, cancel, count=False, *, check_timing=False):
    cmd = [tool("ffprobe"), "-v", "error", "-of", "json", "-show_streams", "-show_format"]
    if count:
        cmd += ["-count_packets"]
    data = json.loads(capture(cmd + ["-i", str(path)], cancel))
    streams = data.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    video = next((s for s in videos if not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise JobError("Die Datei enthält keine abspielbare Videospur.")
    width, height = video["width"], video["height"]
    try:
        sar = Fraction(video.get("sample_aspect_ratio", "1:1").replace(":", "/"))
        if sar > 0:
            width = even(width * sar)
    except (ValueError, ZeroDivisionError):
        pass
    rotation = next((s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s), 0)
    if round(float(rotation)) % 180 == 90:
        width, height = height, width
    fps = None
    for field in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = Fraction(video[field])
        except (KeyError, ValueError, ZeroDivisionError):
            continue
        if 0 < fps <= 240:
            break
    if not fps or not 0 < fps <= 240:
        raise JobError("Die Bildrate der Videospur konnte nicht ermittelt werden.")
    duration = None
    for value in (video.get("duration"), data.get("format", {}).get("duration")):
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(seconds) and seconds > 0:
            duration = seconds
            break
    # Pass whole, ordinary CFR files directly to NVDEC. Other inputs use the same
    # FFmpeg timing, aspect ratio and rotation rules as the pipe input.
    native_frames = None
    if (len(videos) == 1 and video.get("pix_fmt") == "yuv420p"
            and video.get("codec_name") in {"h264", "hevc", "av1", "vp9", "mpeg2video"}
            and video.get("sample_aspect_ratio") in {None, "1:1"}
            and float(rotation) % 360 == 0 and width % 2 == height % 2 == 0):
        try:
            native_count = int(video["nb_frames"])
            if (native_count > 0 and Fraction(video["r_frame_rate"]) == fps
                    and abs(float(video.get("start_time", 0))) < 0.0005
                    and duration is not None and abs(duration * fps - native_count) < 1):
                native_frames = native_count
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass
    variable_fps = check_timing and variable_frame_timing(path, video["index"], cancel)
    video_info = Video(
        even(width), even(height), fps, duration, video["index"],
        any(s.get("codec_type") == "audio" for s in streams),
        video.get("color_transfer") in {"smpte2084", "arib-std-b67"}
        or any("DOVI" in s.get("side_data_type", "") for s in video.get("side_data_list", [])),
        video.get("field_order") in {"tt", "bb", "tb", "bt"},
        None if variable_fps else native_frames,
        video.get("color_space"),
        video.get("color_range"),
        variable_fps=variable_fps,
    )
    return (video_info, int(video.get("nb_read_packets", 0))) if count else video_info


def ffmpeg(*args):
    return [tool("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)]


def prepare_video(video, framing=None):
    if framing is None or (framing.ratio is None and framing.crop is None):
        return video
    try:
        geometry = frame_geometry(video.width, video.height, framing)
    except ValueError as exc:
        raise JobError(str(exc)) from exc
    changed = geometry.crop is not None or (geometry.width, geometry.height) != (video.width, video.height)
    return replace(video, width=geometry.width, height=geometry.height, geometry=geometry,
                   native_frames=None if changed else video.native_frames)


def decode_filters(video):
    geometry = video.geometry
    width, height = ((geometry.source_width, geometry.source_height) if geometry and geometry.crop
                     else (video.width, video.height))
    filters = [f"scale={width}:{height}:flags=lanczos:out_color_matrix=bt709:out_range=tv", "setsar=1"]
    if geometry and geometry.crop:
        filters.append("crop=" + ":".join(map(str, geometry.crop)))
    return ",".join([*filters, f"fps={video.fps_arg}", "format=yuv420p",
                     "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=limited"])


def preview_frame(source, video, seconds, cancel):
    check_cancel(cancel)
    scale = min(1, 1100 / video.width, 750 / video.height)
    width, height = max(1, round(video.width * scale)), max(1, round(video.height * scale))
    return capture(ffmpeg("-filter_threads", "1", "-ss", f"{seconds:.9f}", "-threads", "1", "-i", source,
                          "-map", f"0:{video.stream_index}",
                          "-an", "-frames:v", "1", "-vf", f"scale={width}:{height}:flags=lanczos,setsar=1,format=rgb24",
                          "-c:v", "png", "-threads", "1", "-f", "image2pipe", "pipe:1"), cancel)


def verify_video(dest, video, size, frames, cancel):
    result, actual = probe(dest, cancel, count=True)
    differences = []
    if (result.width, result.height) != size:
        differences.append(f"Auflösung {result.width} × {result.height} statt {size[0]} × {size[1]} px")
    if actual != frames:
        differences.append(f"{actual} statt {frames} Frames")
    if result.fps != video.fps:
        differences.append(f"Bildrate {result.fps} statt {video.fps} fps")
    if differences:
        raise JobError("Exportprüfung fehlgeschlagen: " + "; ".join(differences) + ".")
    return result


def attach_audio(source_video, original, video, start, duration, dest, cancel):
    inputs = ["-i", str(source_video)]
    output = ["-map", "0:v:0", "-c:v", "copy"]
    if video.audio:
        inputs += ["-ss", f"{start:.9f}", "-i", str(original)]
        output += ["-map", "1:a?", "-c:a", "aac", "-b:a", "192k"]
    capture(ffmpeg(*inputs, *output,
                   "-t", f"{duration:.9f}", "-movflags", "+faststart", dest), cancel)


def report_frames(update, method, done, total, started, stage="", approximate=False, start_frame=0,
                  *, device=GPU_DEVICE):
    elapsed = time.monotonic() - started if started is not None else 0
    fps = (done - start_frame) / elapsed if elapsed > 0 and done > start_frame else 0
    remaining = (total - done) / fps if fps and total and done < total else None
    count = f"{done} Frames"
    if total:
        mark = "ca. " if approximate else ""
        count = f"{done} / {mark}{total} Frames"
    label = f"{model_name(method, device)} · {count}"
    if fps:
        rate = f"{fps:.1f}".replace(".", ",")
        label += f" · {rate} FPS"
    if stage:
        label += f" · {stage}"
    update(done, total, label, remaining)


def report_flashvsr_stage(update, stage):
    LOG.info("FlashVSR+ Turbo · %s", stage)
    update(None, None, f"FlashVSR+ Turbo · {stage}", None, stage)


def finish_export(encoded, source, video, start, frames, size, target, cancel, update, method, started,
                  *, device=GPU_DEVICE):
    if method == FLASHVSR_TURBO:
        stage = "Tonspur wird hinzugefügt …" if video.audio else "MP4 wird gespeichert …"
        report_flashvsr_stage(update, stage)
    else:
        report_frames(update, method, frames, frames, started, "MP4 wird gespeichert …", device=device)
    attach_audio(encoded, source, video, start, frames / video.fps, target, cancel)
    if method == FLASHVSR_TURBO:
        report_flashvsr_stage(update, "Ausgabedatei wird geprüft …")
    result = verify_video(target, video, size, frames, cancel)
    if result.audio != video.audio:
        raise JobError("Die Tonspur fehlt in der Ausgabe.")
    check_cancel(cancel)


def stop_process(process):
    if process.poll() is None:
        process.kill()
    process.wait()


def estimated_frames(video, start, duration):
    if video.duration is not None:
        length = video.duration - start
        if duration is not None:
            length = min(length, duration)
    else:
        length = duration
    return max(1, round(length * video.fps)) if length is not None else None


def check_onnx_provider(output, method):
    if TENSORRT_FALLBACK in output:
        details = next(line for line in output.splitlines() if TENSORRT_FALLBACK in line)
        LOG.error("%s", details.decode("utf-8", "replace"))
        raise OnnxProviderError(f"NVEncC konnte TensorRT für {METHODS[method].name} nicht aktivieren. Details stehen im Exportprotokoll.")


def run_nvenc(source, video, start, duration, size, encoded, work, cancel, update, started, native, *,
              method, quality=DEFAULT_QUALITY, native_size=False, passes=1):
    width, height = size
    weights = NVENC_ONNX_TWO_PASS_MODELS if passes == 2 else NVENC_ONNX_MODELS
    onnx_model = weights[method]
    backend = NVENC_ONNX_DIR
    name = backend / NVENC_EXE
    color = ["--colorrange", "auto", "--colormatrix", "auto", "--colorprim", "auto", "--transfer", "auto"]
    # NVEncC's AV reader otherwise estimates and rounds rates to nearby common
    # values, even after FFmpeg has created a CFR pipe. Pin the exact rate that
    # the decoder and final verification use (9.41 forwards --fps as an override).
    reader = ["--avhw", "--fps", video.fps_arg, "--avsync", "forcecfr", "-i", str(source)]
    if not native:
        reader = ["--avsw", "rawvideo", "--input-format", "matroska", "--fps", video.fps_arg,
                  "--avsync", "forcecfr", "-i", "-"]
        color = ["--colorrange", "limited", "--colormatrix", "bt709", "--colorprim", "bt709", "--transfer", "bt709"]
    matrix = (video.matrix or ("bt709" if video.height >= 720 else "smpte170m")) if native else "bt709"
    signal_range = "full" if native and video.color_range == "pc" else "limited"
    color[1], color[3] = signal_range, matrix
    cache = MODELS / "tensorrt" / "nvenc-onnx"
    cache.mkdir(parents=True, exist_ok=True)
    model = os.path.relpath(MODELS / "onnx" / onnx_model, backend)
    resize = "" if native_size else f",out_res={width}x{height},resize={ONNX_RESIZE[method]}"
    vpp = ["--vpp-onnx", f"model={model},provider=tensorrt,prec=fp16,"
           f"colormatrix={matrix},colorrange={signal_range}{resize}",
           "--vpp-onnx-cache-dir", str(cache)]
    qvbr = NVENC_QVBR_BY_CRF[quality]
    args = [str(name), *reader, *vpp,
            "--codec", "h264", "--profile", "high", "--output-depth", "8", "--preset", "p5",
            "--qvbr", str(qvbr), "--sar", "1:1", *color,
            "--log-opt", "color=off", "-o", str(encoded)]
    total = video.native_frames if native else estimated_frames(video, start, duration)
    report_frames(update, method, 0, total, started, "NVDEC" if native else "FFmpeg-Eingabe", approximate=not native)
    progress_log = work / "nvenc.log"
    with ExitStack() as stack:
        logger = stack.enter_context(progress_log.open("wb"))
        progress = stack.enter_context(progress_log.open("rb"))
        decoder = None
        input_stream = subprocess.DEVNULL
        if not native:
            decode_log = stack.enter_context((work / "decode.log").open("w+b"))
            limit = ["-t", f"{duration:.9f}"] if duration is not None else []
            filters = decode_filters(video)
            # Carry matrix and range to the decoder, including on SD sources.
            decode = ffmpeg("-xerror", "-progress", "pipe:2", "-ss", f"{start:.9f}", "-i", source,
                            *limit, "-map", f"0:{video.stream_index}", "-an", "-vf", filters,
                            "-c:v", "rawvideo", "-f", "matroska", "pipe:1")
            LOG.debug("%r", decode)
            decoder = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=decode_log,
                                       stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
            stack.callback(stop_process, decoder)
            input_stream = stack.enter_context(decoder.stdout)
        LOG.info("MP4 · H.264 High (NVENC P5, QVBR %d) · 8 Bit 4:2:0", qvbr)
        LOG.debug("%r", args)
        encoder = subprocess.Popen(args, stdin=input_stream, stdout=logger, stderr=logger,
                                   cwd=backend, creationflags=NO_WINDOW)
        stack.callback(stop_process, encoder)
        if decoder is not None:
            input_stream.close()
        tail = b""
        previous = 0
        sample_time, sample_frame = started, 0
        setup_shown = False
        while encoder.poll() is None:
            check_cancel(cancel)
            data = tail + progress.read(64 * 1024)
            tail = data[-256:]
            check_onnx_provider(data, method)
            if not setup_shown and b"building/loading TensorRT engine" in data:
                setup_shown = True
                report_frames(update, method, 0, total, None, "TensorRT-Engine wird vorbereitet …", approximate=not native)
            done = max((int(match[1]) for match in NVENC_PROGRESS.finditer(data)), default=0)
            if done > previous:
                if previous == 0:
                    sample_time, sample_frame = time.monotonic(), done
                previous = done
                count = max(done, total) if total is not None else None
                report_frames(update, method, done, count, sample_time, approximate=not native, start_frame=sample_frame)
            cancel.wait(0.2)
        check_cancel(cancel)
        recent = progress_log.read_bytes()
        check_onnx_provider(recent, method)
        if encoder.returncode:
            raise subprocess_error(args, recent)
        # Keep the actual encoder summary and filter in the regular export log.
        lines = recent.replace(b"\r", b"\n").splitlines()
        LOG.debug("NVEncC\n%s", b"\n".join(line for line in lines if not NVENC_PROGRESS.search(line)).decode("utf-8", "replace"))
        if decoder is None:
            return video.native_frames
        while decoder.poll() is None:
            check_cancel(cancel)
            cancel.wait(0.1)
        decode_log.seek(0)
        decoded = decode_log.read()
        if decoder.returncode:
            raise subprocess_error(decode, decoded)
        frames = FFMPEG_FRAMES.findall(decoded)
        if not frames or int(frames[-1]) == 0:
            raise JobError("Der gewählte Ausschnitt enthält keine Frames.")
        return int(frames[-1])


def export_nvenc(source, video, start, duration, size, target, work, cancel, update, *,
                 method, quality=DEFAULT_QUALITY, native_size=False, passes=1):
    encoded = work / "nvenc.mp4"
    started = time.monotonic()
    try:
        supported_matrix = video.matrix in ONNX_MATRICES | {None}
        if start == 0 and duration is None and video.native_frames and supported_matrix:
            try:
                frames = run_nvenc(source, video, start, duration, size, encoded, work, cancel, update, started,
                                   True, method=method, quality=quality, native_size=native_size, passes=passes)
                finish_export(encoded, source, video, start, frames, size, target, cancel, update, method, started)
                return frames
            except OnnxProviderError:
                raise
            except JobError as exc:
                LOG.warning("NVDEC-Direkteingabe · %s · erneuter Versuch mit FFmpeg-Eingabe", exc)
                encoded.unlink(missing_ok=True)
                target.unlink(missing_ok=True)
                started = time.monotonic()
        frames = run_nvenc(source, video, start, duration, size, encoded, work, cancel, update, started,
                           False, method=method, quality=quality, native_size=native_size, passes=passes)
        finish_export(encoded, source, video, start, frames, size, target, cancel, update, method, started)
        return frames
    finally:
        encoded.unlink(missing_ok=True)


def run_logged_process(args, cancel, log_path, on_line, *, on_poll=None, **options):
    LOG.debug("%r", args)
    with (log_path.open("wb") as log, log_path.open("rb") as progress,
          subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           creationflags=NO_WINDOW, **options) as process):
        try:
            while True:
                check_cancel(cancel)
                exited = process.poll() is not None
                while line := progress.readline():
                    if not exited and not line.endswith(b"\n"):
                        progress.seek(-len(line), os.SEEK_CUR)
                        break
                    on_line(line.rstrip(b"\r\n"))
                if on_poll is not None:
                    on_poll()
                if exited:
                    break
                cancel.wait(0.2)
        finally:
            stop_process(process)
    check_cancel(cancel)
    output = log_path.read_bytes()
    if process.returncode:
        raise subprocess_error(args, output)
    return output


def flashvsr_frame_reporter(update, total, stage="", *, approximate=False, method=FLASHVSR_TURBO):
    previous = 0
    sample_time, sample_frame = None, 0

    def report(done):
        nonlocal previous, sample_time, sample_frame
        if done <= previous:
            return
        if sample_time is None:
            sample_time, sample_frame = time.monotonic(), done
        previous = done
        count = max(done, total) if total is not None else None
        report_frames(update, method, done, count, sample_time, stage,
                      approximate=approximate, start_frame=sample_frame)

    return report


def run_flashvsr_ffmpeg(args, cancel, log_path, update, total, stage, *, approximate=False):
    report_flashvsr_stage(update, stage)
    report = flashvsr_frame_reporter(update, total, stage, approximate=approximate)

    def on_line(line):
        match = FFMPEG_FRAMES.fullmatch(line)
        if match:
            report(int(match[1]))

    run_logged_process(ffmpeg("-progress", "pipe:1", "-nostats", *args), cancel, log_path, on_line)


def render_flashvsr_turbo(prepared, rendered, padded_size, work, frames, cancel, update):
    python = FLASHVSR_RUNTIME / "runtime" / "python.exe"
    worker = ROOT / "flashvsr_inference.py"
    args = [str(python), "-E", "-s", "-X", "utf8", "-u", str(worker),
            str(FLASHVSR_RUNTIME), str(MODELS / "flashvsr-plus"), str(prepared), str(rendered),
            *map(str, padded_size), tool("ffmpeg")]
    env = dict(os.environ, TRITON_CACHE_DIR=str(APP_DIR / "models" / "flashvsr-plus" / "triton-cache"))
    report = flashvsr_frame_reporter(update, frames)
    phases = {
        b"scalerina_flashvsr=loading": "FlashVSR+ Turbo lädt das Modell …",
        b"scalerina_flashvsr=processing": "FlashVSR+ Turbo berechnet den ersten Abschnitt …",
    }
    done = 0

    def on_line(line):
        nonlocal done
        if line == b"TinyDecoder complete":
            report_flashvsr_stage(update, "Zwischenvideo wird abgeschlossen …")
            return
        if line in phases:
            update(None, None, phases[line])
        # The pinned FlashVSR runner reports frames per decoded segment.
        match = re.fullmatch(rb"Decode segment \d+(?:/\d+)? .+ (\d+) output frames", line)
        if match:
            done = min(frames, done + int(match[1]))
            report(done)

    update(None, None, "FlashVSR+ Turbo startet CUDA …")
    output = run_logged_process(args, cancel, work / "flashvsr.log", on_line,
                                cwd=FLASHVSR_RUNTIME, env=env)
    LOG.info("%s", output.decode("utf-8", "replace").strip())


def export_flashvsr_turbo(source, video, start, duration, size, target, work, cancel, update,
                          *, quality=DEFAULT_QUALITY):
    width, height = size
    padded_width, padded_height = ((edge + 127) // 128 * 128 for edge in size)
    right, bottom = padded_width - width, padded_height - height
    filters = [decode_filters(video), f"scale={width}:{height}:flags=bicubic"]
    if right or bottom:
        filters += [f"pad={padded_width}:{padded_height}:0:0",
                    f"fillborders=right={right}:bottom={bottom}:mode=smear"]
    filters += ["scale=flags=accurate_rnd:in_color_matrix=bt709:in_range=tv:out_range=pc", "format=rgb24"]
    prepared, rendered, encoded = (work / name for name in ("flashvsr-input.mp4", "flashvsr-render.mp4",
                                                            "flashvsr-encoded.mp4"))
    limit = ["-t", f"{duration:.9f}"] if duration is not None else []
    started = time.monotonic()
    try:
        run_flashvsr_ffmpeg(
            ("-xerror", "-ss", f"{start:.9f}", "-i", source, *limit, "-map", f"0:{video.stream_index}",
             "-an", "-vf", ",".join(filters), "-c:v", "libx264rgb", "-preset", "ultrafast", "-crf", "0", prepared),
            cancel, work / "flashvsr-prepare.log", update, estimated_frames(video, start, duration),
            "Ausschnitt wird vorbereitet …", approximate=True,
        )
        report_flashvsr_stage(update, "Vorbereiteter Ausschnitt wird geprüft …")
        _, frames = probe(prepared, cancel, count=True)
        if frames < 1:
            raise JobError("Der gewählte Ausschnitt enthält keine Frames.")
        LOG.info("FlashVSR+ Turbo · Ziel %s · ausgerichtet %d × %d · %d Frames",
                 size, padded_width, padded_height, frames)
        render_flashvsr_turbo(prepared, rendered, (padded_width, padded_height), work, frames, cancel, update)
        report_flashvsr_stage(update, "Zwischenvideo wird geprüft …")
        result, rendered_frames = probe(rendered, cancel, count=True)
        if rendered_frames != frames or (result.width, result.height) != (padded_width, padded_height):
            raise JobError("FlashVSR+ Turbo hat nicht alle Eingabeframes in der erwarteten Größe ausgegeben.")
        output_filter = (f"crop={width}:{height}:0:0,"
                         "scale=flags=accurate_rnd:in_range=pc:out_color_matrix=bt709:out_range=tv,"
                         "format=yuv420p,setsar=1")
        LOG.info("FlashVSR+ Turbo · MP4 H.264 (libx264, CRF %d)", quality)
        run_flashvsr_ffmpeg(
            ("-xerror", "-r", video.fps_arg, "-i", rendered, "-an", "-vf", output_filter,
             "-c:v", "libx264", "-preset", "medium", "-crf", quality, "-profile:v", "high",
             "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
             "-color_trc", "bt709", encoded),
            cancel, work / "flashvsr-encode.log", update, frames, "MP4 wird erstellt …",
        )
        finish_export(encoded, source, video, start, frames, size, target, cancel, update,
                      FLASHVSR_TURBO, started)
        report_flashvsr_stage(update, "Zwischendateien werden entfernt …")
        return frames
    finally:
        for path in (prepared, rendered, encoded):
            path.unlink(missing_ok=True)


def export_video_model(source, video, start, duration, size, target, work, cancel, update, *,
                       method, quality=DEFAULT_QUALITY):
    started = time.monotonic()
    width, height = size
    name = model_name(method, GPU_DEVICE)
    with tempfile.TemporaryDirectory(prefix=method + "-", dir=work) as temp:
        folder = Path(temp)
        prepared, encoded = folder / "input.mp4", folder / "encoded.mp4"
        worker_output = folder / "render"
        frames_dir = folder / "render_frames" / "input"
        limit = ["-t", f"{duration:.9f}"] if duration is not None else []
        update(None, None, f"{name} · Ausschnitt wird vorbereitet …")
        filters = decode_filters(video) + (
            ",scale=flags=accurate_rnd:in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24"
        )
        capture(ffmpeg("-xerror", "-ss", f"{start:.9f}", "-i", source, *limit,
                       "-map", f"0:{video.stream_index}", "-an", "-vf", filters,
                       "-c:v", "libx264rgb", "-preset", "ultrafast", "-crf", "0", prepared), cancel)
        input_video, frames = probe(prepared, cancel, count=True)
        if frames < 1:
            raise JobError("Der gewählte Ausschnitt enthält keine Frames.")

        _, _, weights = video_model_paths(APP_DIR, method)
        args = video_worker_command(APP_DIR, ROOT, method, "render", weights, prepared,
                                    worker_output, input_video.height, width, height, tool("ffmpeg"))
        update(None, None, f"{name} · Modell wird geladen …")
        report = flashvsr_frame_reporter(update, frames, method=method)
        written = 0

        def report_output():
            nonlocal written
            visible = next(frames_dir.parent.glob(".input.part-*"), frames_dir)
            while written < frames and (visible / f"{written + 1:06d}.png").is_file():
                written += 1
            report(written)

        output = run_logged_process(args, cancel, folder / "model.log", lambda line: None,
                                    on_poll=report_output)
        LOG.info("%s", output.decode("utf-8", "replace").strip())
        if written != frames or sum(1 for path in frames_dir.glob("*.png")) != frames:
            raise JobError("Das Modell hat nicht alle Eingabeframes ausgegeben.")
        update(None, None, f"{name} · MP4 wird erstellt …")
        filters = (f"scale={width}:{height}:flags=accurate_rnd+bilinear:in_range=pc:"
                   "out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1")
        capture(ffmpeg("-xerror", "-framerate", video.fps_arg, "-start_number", "1",
                       "-i", frames_dir / "%06d.png", "-an", "-vf", filters,
                       "-c:v", "libx264", "-preset", "medium", "-crf", quality, "-profile:v", "high",
                       "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
                       "-color_trc", "bt709", encoded), cancel)
        finish_export(encoded, source, video, start, frames, size, target, cancel, update, method, started)
        return frames


def export_lanczos(source, video, start, duration, size, target, work, cancel, update, *, quality):
    encoded = work / "lanczos.mp4"
    limit = ["-t", f"{duration:.9f}"] if duration is not None else []
    resize = f"scale={size[0]}:{size[1]}:flags=lanczos+accurate_rnd"
    args = ffmpeg("-xerror", "-progress", "pipe:1", "-ss", f"{start:.9f}", "-i", source, *limit,
                  "-map", f"0:{video.stream_index}", "-an", "-vf", f"{decode_filters(video)},{resize}",
                  "-c:v", "libx264", "-preset", "medium", "-crf", quality, "-profile:v", "high",
                  "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
                  "-color_trc", "bt709", encoded)
    total = estimated_frames(video, start, duration)
    started = time.monotonic()

    def on_line(line):
        match = FFMPEG_FRAMES.fullmatch(line)
        if match:
            done = int(match[1])
            count = max(done, total) if total is not None else None
            report_frames(update, LANCZOS, done, count, started, approximate=True)

    report_frames(update, LANCZOS, 0, total, started, approximate=True)
    output = run_logged_process(args, cancel, work / "lanczos.log", on_line)
    counts = FFMPEG_FRAMES.findall(output)
    if not counts or int(counts[-1]) == 0:
        raise JobError("Der gewählte Ausschnitt enthält keine Frames.")
    frames = int(counts[-1])
    finish_export(encoded, source, video, start, frames, size, target, cancel, update, LANCZOS, started)
    return frames


def export_cpu(source, video, start, duration, size, target, work, cancel, update, *,
               method, quality=DEFAULT_QUALITY, passes=1):
    weights = NVENC_ONNX_TWO_PASS_MODELS if passes == 2 else NVENC_ONNX_MODELS
    model = MODELS / "onnx" / weights[method]
    factor = METHODS[method].scale ** passes
    model_width, model_height = video.width * factor, video.height * factor
    limit = ["-t", f"{duration:.9f}"] if duration is not None else []
    rgb_filter = ("scale=flags=accurate_rnd:in_color_matrix=bt709:in_range=tv:out_range=pc,"
                  "format=rgb48le")
    decode = ffmpeg("-xerror", "-progress", "pipe:2", "-ss", f"{start:.9f}", "-i", source,
                    *limit, "-map", f"0:{video.stream_index}", "-an",
                    "-vf", f"{decode_filters(video)},{rgb_filter}", "-c:v", "rawvideo",
                    "-f", "rawvideo", "pipe:1")
    python = Path(sys.executable).with_name("python.exe") if WINDOWS else Path(sys.executable)
    if getattr(sys, "frozen", False):
        python = ROOT / "runtime" / "python" / "python.exe"
    infer = [str(python), "-u", str(ROOT / "cpu_inference.py"), str(model), str(video.width),
             str(video.height), str(model_width), str(model_height)]
    to_yuv = (f"scale={size[0]}:{size[1]}:flags=lanczos+accurate_rnd:in_range=pc:"
              "out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1")
    encoded = work / "cpu.mp4"
    encode = ffmpeg("-xerror", "-f", "rawvideo", "-pixel_format", "rgb48le", "-video_size",
                    f"{model_width}x{model_height}", "-framerate", video.fps_arg, "-i", "pipe:0",
                    "-an", "-vf", to_yuv, "-c:v", "libx264", "-preset", "medium", "-crf", quality,
                    "-profile:v", "high", "-colorspace", "bt709", "-color_range", "tv",
                    "-color_primaries", "bt709", "-color_trc", "bt709", encoded)
    total = estimated_frames(video, start, duration)
    report_frames(update, method, 0, total, None, "CPU-Modell wird geladen …", approximate=True,
                  device=CPU_DEVICE)
    LOG.info("MP4 · H.264 High (libx264, CRF %d) · 8 Bit 4:2:0", quality)
    started = time.monotonic()
    with ExitStack() as stack:
        processes = []
        for stage, args in (("decode", decode), ("onnx-cpu", infer), ("encode", encode)):
            log_path = work / f"{stage}.log"
            log_stream = stack.enter_context(log_path.open("wb"))
            stdin = processes[-1][0].stdout if processes else subprocess.DEVNULL
            LOG.debug("%r", args)
            process = subprocess.Popen(args, stdin=stdin, stderr=log_stream,
                stdout=subprocess.DEVNULL if stage == "encode" else subprocess.PIPE, creationflags=NO_WINDOW)
            stack.callback(stop_process, process)
            processes.append((process, args, log_path))
            if stdin != subprocess.DEVNULL:
                stdin.close()
        progress = stack.enter_context((work / "onnx-cpu.log").open("rb"))
        tail = b""
        last_done = -1
        sample_time, sample_frame = None, 0
        while any(process.poll() is None for process, _, _ in processes):
            check_cancel(cancel)
            data = tail + progress.read(64 * 1024)
            ready = b"model_ready=1" in data
            tail = data[-64:]
            done = max((int(n) for n in FFMPEG_FRAMES.findall(data)), default=0)
            if done > last_done and (ready or done):
                last_done = done
                if done and sample_time is None:
                    sample_time, sample_frame = time.monotonic(), done
                count = max(done, total) if total is not None else None
                report_frames(update, method, done, count, sample_time, "CPU", approximate=True,
                              start_frame=sample_frame, device=CPU_DEVICE)
            cancel.wait(0.1)
        check_cancel(cancel)
        # A substantive model error can also make FFmpeg report an empty input.
        # Prefer the model diagnostic, unless FFmpeg closed the output pipe.
        model_failed = processes[1][0].returncode == 1
        for index in ((1, 0, 2) if model_failed else (2, 0, 1)):
            process, args, log_path = processes[index]
            if process.returncode:
                raise subprocess_error(args, log_path.read_bytes())
        input_counts = FFMPEG_FRAMES.findall(processes[0][2].read_bytes())
        model_counts = FFMPEG_FRAMES.findall(processes[1][2].read_bytes())
        if not input_counts or int(input_counts[-1]) == 0:
            raise JobError("Der gewählte Ausschnitt enthält keine Frames.")
        frames = int(input_counts[-1])
        if not model_counts or int(model_counts[-1]) != frames:
            raise JobError("Die CPU-Verarbeitung hat nicht alle Eingabeframes ausgegeben.")
    finish_export(encoded, source, video, start, frames, size, target, cancel, update, method, started,
                  device=CPU_DEVICE)
    return frames


def commit_result(temp, output, source_stem, method, height, *, passes=1):
    digest = sha256(source_stem.casefold().encode("utf-8")).hexdigest()
    encoded = source_stem.encode("utf-8")
    stem = source_stem if len(encoded) <= 180 else encoded[:168].decode("utf-8", "ignore") + "-" + digest[:10]
    pattern = re.compile(rf"{re.escape(stem.casefold())}_([0-9]{{2,}})(?:_[a-z0-9.-]+)*")

    def next_number():
        return 1 + max((int(match[1]) for path in output.iterdir() if path.suffix.lower() == ".mp4"
                        and (match := pattern.fullmatch(path.stem.casefold())) and path.is_file()), default=0)

    number = next_number()
    for _ in range(100_000):
        reservation = output / f".scalerina-{digest[:20]}-{number}.lock"
        try:
            reservation.mkdir()
        except FileExistsError:
            number += 1
            continue
        try:
            current = next_number()
            if current > number:
                number = current
                continue
            pass_label = "-2Pass" if passes == 2 else ""
            target = output / f"{stem}_{number:02d}_{METHODS[method].filename_label}{pass_label}_{height}p.mp4"
            if WINDOWS:
                temp.rename(target)
            else:
                try:
                    os.link(temp, target)
                except OSError as exc:
                    if exc.errno not in {EACCES, ENOSYS, ENOTSUP, EPERM, EXDEV}:
                        raise
                    # Reserve the name separately on filesystems without hard links.
                    # Both paths already live on the output filesystem.
                    with target.open("xb"):
                        pass
                    try:
                        temp.replace(target)
                    except BaseException:
                        target.unlink(missing_ok=True)
                        raise
                else:
                    temp.unlink()
            return target
        except FileExistsError:
            number += 1
        finally:
            reservation.rmdir()
    raise JobError("Für dieses Video ist keine freie Dateinummer verfügbar.")


def output_size(video, height):
    ratio = video.geometry.ratio if video.geometry else Fraction(video.width, video.height)
    if height in {"2×", "4×"}:
        choice = height
        scale = 2 if height == "2×" else 4
        height = video.height * scale
        width = even(height * ratio)
        if width > 4096 or height > 4096:
            raise JobError(f"{choice} ergibt {width} × {height} px. Scalerina gibt bis zu "
                           "4096 px je Seite aus. Bitte eine kleinere Zielgröße wählen.")
    else:
        if not isinstance(height, int):
            raise JobError("Bitte eine gültige Zielgröße auswählen.")
        if height <= video.height:
            raise JobError(f"Die Zielhöhe muss über der Eingangshöhe von {video.height} px liegen.")
        width = even(height * ratio)
    if not (64 <= width <= 4096 and 64 <= height <= 4096):
        raise JobError("Die Ausgabegröße liegt außerhalb von 64–4096 px je Seite.")
    return width, height


def second_pass_available(video, size, method):
    scale = METHODS[method].scale
    # Target sizes are height-based. Codec rounding of the width alone must
    # not activate another AI pass when the native output already covers it.
    return method in NVENC_ONNX_TWO_PASS_MODELS and size[1] > video.height * scale


def inspect_export(source, height, start, duration, cancel, *, framing=None):
    if not source.is_file():
        raise JobError("Bitte eine vorhandene Videodatei auswählen.")
    if start < 0 or not math.isfinite(start) or (duration is not None and
       (duration <= 0 or not math.isfinite(duration))):
        raise JobError("Startzeit und Länge des Ausschnitts prüfen.")
    video = probe(source, cancel, check_timing=True)
    if video.hdr or video.interlaced:
        raise JobError("Scalerina verarbeitet progressive SDR-Videos. HDR und Halbbildmaterial bitte vorab umwandeln.")
    if video.duration is not None and start >= video.duration:
        raise JobError("Die Startzeit liegt hinter dem Videoende.")
    video = prepare_video(video, framing)
    return video, output_size(video, height)


def run_job(source, output, methods, height, start, duration, cancel, update, on_start, on_result,
            media=None, *, quality=DEFAULT_QUALITY, second_pass=False, framing=None, device=GPU_DEVICE):
    if quality not in QUALITY_LEVELS.values():
        raise JobError("Bitte eine gültige Videoqualität auswählen.")
    unknown = set(methods) - METHODS.keys()
    if unknown:
        raise JobError(f"Unbekanntes Verfahren: {', '.join(sorted(unknown))}.")
    if FLASHVSR_TURBO in methods and device != GPU_DEVICE:
        raise JobError("FlashVSR+ Turbo benötigt eine NVIDIA-GPU.")
    if device != GPU_DEVICE and any(method in VIDEO_MODELS for method in methods):
        raise JobError("Diese Videoverfahren benötigen eine NVIDIA-GPU.")
    if not methods:
        raise JobError("Bitte ein Verfahren auswählen.")
    if device not in {CPU_DEVICE, GPU_DEVICE}:
        raise JobError("Bitte ein gültiges Verarbeitungsgerät auswählen.")
    video, size = media or inspect_export(source, height, start, duration, cancel, framing=framing)
    size = output_size(video, height)
    if video.variable_fps:
        LOG.info("Variable Eingangsbildrate · konstante Ausgabe mit %s fps", video.fps_arg)
    if video.geometry:
        LOG.info("Seitenverhältnis %s · vorbereitet %d × %d px · Beschnitt %s",
                 video.geometry.ratio, video.width, video.height, video.geometry.crop or "ohne")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scalerina-", dir=output) as tmp:
        work = Path(tmp).resolve()
        result = work / "result.mp4"
        for method in methods:
            check_cancel(cancel)
            started = time.monotonic()
            on_start(method)
            try:
                passes = 2 if second_pass and second_pass_available(video, size, method) else 1
                scale = METHODS[method].scale ** passes
                pass_label = "2 KI-Durchläufe" if passes == 2 else "1 KI-Durchlauf"
                if method == LANCZOS:
                    LOG.info("Lanczos · %d × %d → %d × %d px", video.width, video.height, *size)
                elif method == FLASHVSR_TURBO or method in VIDEO_MODELS:
                    LOG.info("%s · %s · %d × %d → %d × %d px",
                             model_name(method, device), pass_label, video.width, video.height, *size)
                else:
                    LOG.info("%s · %s · %d × %d → %d × %d → %d × %d px",
                             model_name(method, device), pass_label, video.width, video.height,
                             video.width * scale, video.height * scale, *size)
                job_update = update
                if passes == 2:
                    def job_update(done, total, message, *estimate):
                        update(done, total, message + " · 2 KI-Durchläufe", *estimate)
                if method == LANCZOS:
                    frames = export_lanczos(source, video, start, duration, size, result, work,
                                            cancel, job_update, quality=quality)
                elif method == FLASHVSR_TURBO:
                    frames = export_flashvsr_turbo(source, video, start, duration, size, result, work,
                                                  cancel, job_update, quality=quality)
                elif method in VIDEO_MODELS:
                    frames = export_video_model(source, video, start, duration, size, result, work,
                                                cancel, job_update, method=method, quality=quality)
                elif device == CPU_DEVICE:
                    frames = export_cpu(source, video, start, duration, size, result, work, cancel, job_update,
                                        method=method, quality=quality, passes=passes)
                else:
                    frames = export_nvenc(source, video, start, duration, size, result, work, cancel, job_update,
                                          method=method, quality=quality, passes=passes,
                                          native_size=size == (video.width * scale, video.height * scale))
                if method == FLASHVSR_TURBO:
                    report_flashvsr_stage(update, "Ausgabedatei wird abgelegt …")
                dest = commit_result(result, output, source.stem, method, size[1], passes=passes)
            except (JobError, OSError, ValueError) as exc:
                LOG.exception("Modell %s", method)
                on_result(ModelResult(method, None, time.monotonic() - started, str(exc)))
            else:
                elapsed = time.monotonic() - started
                throughput = frames / elapsed
                LOG.info("%s · %d Frames · %.2f s · %.2f Export-FPS · %.2f× Echtzeit",
                         model_name(method, device), frames, elapsed, throughput, throughput / video.fps)
                on_result(ModelResult(method, dest, elapsed))
            finally:
                result.unlink(missing_ok=True)
