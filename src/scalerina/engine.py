"""Local video exports with NVEncC or CPU ONNX Runtime and FFmpeg."""
from contextlib import ExitStack, nullcontext
import animation_input as anim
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
from struct import unpack
import subprocess
import sys
import tempfile
import time

import psutil

from cuda_runtime import model_python
from onnx_backends import PROVIDERS
from workflows import (FLASHVSR_RUNTIME, FLASHVSR_TURBO, GPU_DEVICE, LANCZOS, METHODS,
                       NVENC_ONNX_MODELS, ONNX_RESIZE, RELATIVE_TARGETS, model_name)
from export_control import ExportControl, paused_time, stop_process, track_process
from worker_session import WorkerError, WorkerSession
from framing import FrameGeometry, frame_geometry
from video_diffusion_config import RECAVSR, VIDEO_MODELS, video_model_paths, video_worker_command

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT.parent if ROOT.name == "_internal" else ROOT.parents[1]
ASSETS = (ROOT if ROOT.name == "_internal" else APP_DIR) / "assets"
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
MUX_IDLE_SECONDS = 60
PROBE_TIMEOUT_SECONDS = 60
TENSORRT_FALLBACK = b"TensorRT provider is unavailable; falling back to CUDA"


class JobError(RuntimeError):
    pass


class OnnxProviderError(JobError):
    pass


class RecordingFormatError(JobError):
    pass


class MuxStalled(JobError):
    pass


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class FrameWindow:
    origin: float
    first: int
    stop: int
    warmup: int = 0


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
    window: FrameWindow | None = None
    copy_audio: bool = False
    animation_path: Path | None = None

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
    fps: float | None = None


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
    if isinstance(cancel, ExportControl):
        cancel.checkpoint()
    if cancel.is_set():
        raise Cancelled


def subprocess_error(args, error):
    if isinstance(error, bytes):
        error = error.decode("utf-8", errors="replace")
    LOG.error("%s: %s", args[0], error)
    return JobError(f"{Path(args[0]).stem}: {(error or '').strip()[-700:] or 'Fehler bei der Ausführung.'}")


def capture(args, cancel, *, cwd=None, timeout=None):
    LOG.debug("%r", args)
    with (subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           creationflags=NO_WINDOW, stdin=subprocess.DEVNULL, cwd=cwd) as process,
          track_process(cancel, process)):
        deadline = export_time() + timeout if timeout is not None else None
        try:
            while True:
                check_cancel(cancel)
                interval = 0.25
                if deadline is not None:
                    remaining = deadline - export_time()
                    if remaining <= 0:
                        LOG.error("Analysis timeout after %s seconds: %r", timeout, args)
                        raise JobError(f"{Path(args[0]).stem}: Zeitlimit der Analyse überschritten.")
                    interval = min(interval, remaining)
                try:
                    out, err = process.communicate(timeout=interval)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode:
                raise subprocess_error(args, err)
            return out
        except BaseException:
            if process.poll() is None:
                stop_process(process)
                process.communicate()
            raise


def file_sha256(path, cancel):
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 2**20):
            check_cancel(cancel)
            digest.update(block)
    return digest.hexdigest()


def variable_frame_timing(path, stream_index, cancel, duration=None):
    # Compare intervals across samples as well as within each sample. Adjacent
    # constant-rate sections can have different frame rates.
    starts = [0]
    if duration and duration > 4:
        starts.extend((duration * 0.5, duration * 0.85))
    smallest = largest = None
    for start in starts:
        data = json.loads(capture([
            tool("ffprobe"), "-v", "error", "-of", "json", "-select_streams", str(stream_index),
            "-read_intervals", f"{start:.6f}%+#150", "-show_packets", "-show_entries", "packet=pts",
            "-i", str(path),
        ], cancel, timeout=PROBE_TIMEOUT_SECONDS))
        packets = data.get("packets", ())
        ticks = sorted({int(p["pts"]) for p in packets if p.get("pts") not in {None, "N/A"}})
        if len(packets) == 150:
            ticks = ticks[:-16]
        intervals = [b - a for a, b in zip(ticks, ticks[1:])]
        if intervals:
            low, high = min(intervals), max(intervals)
            smallest = low if smallest is None else min(smallest, low)
            largest = high if largest is None else max(largest, high)
            if largest - smallest > 1:
                return True
    return False


def animation_source(source, cancel):
    if Path(source).suffix.lower() not in anim.EXTENSIONS:
        return nullcontext(source)
    return anim.video_input(source, tool("ffmpeg"), lambda: check_cancel(cancel))


def probe(path, cancel, count=False, *, check_timing=False):
    if Path(path).suffix.lower() in anim.EXTENSIONS:
        with animation_source(path, cancel) as actual:
            return probe(actual, cancel, count, check_timing=check_timing)
    cmd = [tool("ffprobe"), "-v", "error", "-of", "json", "-show_streams", "-show_format"]
    if count:
        cmd += ["-count_packets"]
    # Packet counting reads the whole file and can legitimately take much longer.
    data = json.loads(capture(cmd + ["-i", str(path)], cancel,
                              timeout=None if count else PROBE_TIMEOUT_SECONDS))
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
    variable_fps = check_timing and variable_frame_timing(path, video["index"], cancel, duration)
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video_info = Video(
        even(width), even(height), fps, duration, video["index"],
        bool(audio),
        video.get("color_transfer") in {"smpte2084", "arib-std-b67"}
        or any("DOVI" in s.get("side_data_type", "") for s in video.get("side_data_list", [])),
        video.get("field_order") in {"tt", "bb", "tb", "bt"},
        None if variable_fps else native_frames,
        video.get("color_space"),
        video.get("color_range"),
        variable_fps=variable_fps,
        copy_audio=(Path(path).suffix.lower() in {".mp4", ".m4v", ".mov"} and bool(audio)
                    and all(s.get("codec_name") == "aac" for s in audio)),
    )
    return (video_info, int(video.get("nb_read_packets", 0))) if count else video_info


def ffmpeg(*args, loglevel="error"):
    return [tool("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", loglevel, "-y", *map(str, args)]


def ffmpeg_frame_rate(fps):
    # av_parse_video_rate limits both terms to 1_001_000. Limit the larger
    # term up front so filters, encoders and verification use the same rate.
    limit = 1_001_000
    if fps > 1:
        return 1 / (1 / fps).limit_denominator(limit)
    # FFmpeg retries with a larger limit for rates this small.
    return fps.limit_denominator(limit) or fps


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


def source_args(source, video, start):
    source = video.animation_path or source
    window = video.window
    if window is None:
        return ["-ss", f"{start:.9f}", "-i", source]
    # Keep the original timestamp grid even after a keyframe seek (also for VFR).
    seek = max(0, window.origin + float(window.first / video.fps) - 2)
    return ["-copyts", "-start_at_zero", "-noaccurate_seek", "-ss", f"{seek:.9f}", "-i", source]


def window_timing(video):
    w = video.window
    if w is None:
        return f"fps={video.fps_arg}"
    return (f"trim=start={w.origin:.9f},setpts=PTS-{w.origin:.9f}/TB,"
            f"fps={video.fps_arg}:start_time={float(w.first / video.fps):.9f},"
            f"trim=start_pts={w.first}:end_pts={w.stop},setpts=PTS-STARTPTS")


def decode_filters(video):
    geometry = video.geometry
    width, height = ((geometry.source_width, geometry.source_height) if geometry and geometry.crop
                     else (video.width, video.height))
    filters = [f"scale={width}:{height}:flags=lanczos:out_color_matrix=bt709:out_range=tv", "setsar=1"]
    if geometry and geometry.crop:
        filters.append("crop=" + ":".join(map(str, geometry.crop)))
    return ",".join([*filters, window_timing(video), "format=yuv420p",
                     "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=limited"])


def preview_frame(source, video, seconds, cancel):
    if Path(source).suffix.lower() in anim.EXTENSIONS:
        with animation_source(source, cancel) as actual:
            return preview_frame(actual, video, seconds, cancel)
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


def run_mux(args, dest, duration, cancel, report, cwd):
    last_progress = export_time()
    position = 0
    written = 0
    indexing = False
    last_percent = -1

    def on_line(line):
        nonlocal last_progress, position, indexing, last_percent
        if b"Starting second pass: moving the moov atom" in line:
            indexing = True
            last_progress = export_time()
            report("MP4-Index wird geschrieben …")
        if indexing or not line.startswith(b"out_time_us="):
            return
        value = line.partition(b"=")[2]
        if value.isdigit() and int(value) > position:
            position = int(value)
            last_progress = export_time()
            percent = min(99, int(position / (duration * 10_000)))
            if percent > last_percent:
                report(f"{percent} %")
                last_percent = percent

    def check_progress(process):
        nonlocal last_progress, written
        # Faststart rewrites the file in place, often without changing its size.
        if indexing:
            try:
                size = psutil.Process(process.pid).io_counters().write_bytes
            except (AttributeError, psutil.Error):
                size = dest.stat().st_mtime_ns if dest.exists() else 0
        else:
            size = dest.stat().st_size if dest.exists() else 0
        now = export_time()
        if size != written:
            written = size
            last_progress = now
        elif now - last_progress >= MUX_IDLE_SECONDS:
            LOG.error("MP4 stalled: position=%d us, indexing=%s, output=%s", position, indexing, dest)
            raise MuxStalled("FFmpeg meldet beim Speichern der MP4 keinen Fortschritt mehr.")

    run_logged_process(args, cancel, dest.with_suffix(".mux.log"), on_line, on_poll=check_progress, cwd=cwd)


def attach_audio(source_video, original, video, start, duration, dest, cancel, report, *, concat_clock=None):
    inputs = ["-f", "concat", "-safe", "1"] if concat_clock else []
    inputs += ["-i", source_video.name if concat_clock else str(source_video)]
    output = ["-map", "0:v:0", "-c:v", "copy"]
    if concat_clock:
        output += ["-bsf:v", concat_clock, "-video_track_timescale", video.fps.numerator]
    if video.audio:
        if start:
            inputs += ["-ss", f"{start:.9f}"]
        inputs += ["-vn", "-sn", "-dn", "-i", str(original.resolve())]
        output += ["-map", "1:a?"]
    cwd = source_video.parent if concat_clock else None

    def mux(copy):
        audio = []
        if video.audio:
            audio = ["-c:a", "copy"] if copy else ["-c:a", "aac", "-b:a", "192k"]
        args = ffmpeg("-nostats", "-progress", "pipe:1", *inputs, *output, *audio,
                      "-t", f"{duration:.9f}", "-movflags", "+faststart", dest.resolve(), loglevel="info")
        run_mux(args, dest, duration, cancel, report, cwd)

    try:
        mux(video.copy_audio)
    except JobError as exc:
        if not video.copy_audio or isinstance(exc, MuxStalled):
            raise
        check_cancel(cancel)
        LOG.warning("AAC copy failed, retrying with AAC encoder: %s", exc)
        report("Tonspur wird kodiert …")
        mux(False)


def export_time():
    return time.monotonic() - paused_time.get()


def format_fps(fps):
    return f"{fps:.1f}".replace(".", ",") + " FPS"


def report_frames(update, method, done, total, started, stage="", approximate=False, start_frame=0,
                  *, device=GPU_DEVICE):
    elapsed = export_time() - started if started is not None else 0
    fps = (done - start_frame) / elapsed if elapsed > 0 and done > start_frame else 0
    remaining = (total - done) / fps if fps and total and done < total else None
    count = f"{done} Frames"
    if total:
        mark = "ca. " if approximate else ""
        count = f"{done} / {mark}{total} Frames"
    label = f"{model_name(method, device)} · {count}"
    if fps:
        label += f" · {format_fps(fps)}"
    if stage:
        label += f" · {stage}"
    update(done, total, label, remaining, stage or "Wird verarbeitet …")


def report_export_stage(update, method, stage, *, frames=None):
    name = METHODS[method].name
    LOG.info("%s · %s", name, stage)
    update(frames, frames, f"{name} · {stage}", None, stage)


def finish_export(encoded, source, video, start, frames, size, target, cancel, update, method, *, concat_clock=None):
    if video.window:
        verify_video(encoded, video, size, frames - video.window.warmup, cancel)
        encoded.replace(target)
        return
    stage = "Tonspur wird hinzugefügt …" if video.audio else "MP4 wird gespeichert …"
    if concat_clock:
        stage = "MP4 wird abgeschlossen …"
    report_export_stage(update, method, stage, frames=frames)

    def report(detail):
        label = f"{stage} · {detail}" if detail.endswith("%") else detail
        report_export_stage(update, method, label, frames=frames)

    attach_audio(encoded, source, video, start, frames / video.fps, target, cancel, report, concat_clock=concat_clock)
    report_export_stage(update, method, "Ausgabedatei wird geprüft …", frames=frames)
    result = verify_video(target, video, size, frames, cancel)
    if video.audio and not result.audio:
        # A source can have audio entirely outside the selected interval.
        sample = capture(ffmpeg("-ss", f"{start:.9f}", "-i", source, "-t", f"{frames / video.fps:.9f}",
                                "-map", "0:a", "-frames:a", "1", "-c:a", "pcm_s16le",
                                "-f", "framecrc", "pipe:1"), cancel)
        if any(line and not line.startswith(b"#") for line in sample.splitlines()):
            raise JobError("Die Tonspur fehlt in der Ausgabe.")
    check_cancel(cancel)


def estimated_frames(video, start, duration):
    if video.window:
        return video.window.stop - video.window.first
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
              method, quality=DEFAULT_QUALITY, native_size=False, fragmented=False):
    width, height = size
    onnx_model = NVENC_ONNX_MODELS[method]
    backend = NVENC_ONNX_DIR
    name = backend / NVENC_EXE
    color = ["--colorrange", "auto", "--colormatrix", "auto", "--colorprim", "auto", "--transfer", "auto"]
    # NVEncC's AV reader otherwise estimates and rounds rates to nearby common
    # values, even after FFmpeg has created a CFR pipe. Pin the exact rate that
    # the decoder and final verification use (9.41 forwards --fps as an override).
    first = video.window.first if video.window else 0
    if native:
        # NVEncC 9.41 rejects forcecfr with --trim. Native resume is only
        # used for CFR input and --fps still pins its exact frame rate.
        timing = ["--trim", f"{first}:0"] if first else ["--avsync", "forcecfr"]
        reader = ["--avhw", "--fps", video.fps_arg, *timing, "-i", str(source)]
    else:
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
    mux = []
    if fragmented:
        # NVEncC otherwise replaces our movflags with faststart, which writes
        # the MP4 index only when the entire export finishes.
        mux = ["--no-mp4opt", "--output-buf", "0", "--gop-len", "32", "--mux-option", "movflags:+frag_keyframe+empty_moov+default_base_moof+negative_cts_offsets",
               "--mux-option", "flush_packets:1", "--mux-option", f"video_track_timescale:{video.fps.numerator}"]
    args = [str(name), *reader, *vpp,
            "--codec", "h264", "--profile", "high", "--output-depth", "8", "--preset", "p5",
            "--qvbr", str(qvbr), "--sar", "1:1", *color,
            "--log-opt", "color=off", *mux, "-o", str(encoded)]
    if native:
        total = video.native_frames - first
    elif video.window and video.window.stop == OPEN_ENDED_WINDOW:
        estimate = estimated_frames(replace(video, window=None), start, duration)
        total = max(1, estimate - first) if estimate is not None else None
    else:
        total = estimated_frames(video, start, duration)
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
            decode = ffmpeg("-xerror", "-progress", "pipe:2", *source_args(source, video, start),
                            *limit, "-map", f"0:{video.stream_index}", "-an", "-vf", filters,
                            "-c:v", "rawvideo", "-f", "matroska", "pipe:1")
            LOG.debug("%r", decode)
            decoder = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=decode_log,
                                       stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
            stack.enter_context(track_process(cancel, decoder))
            stack.callback(stop_process, decoder)
            input_stream = stack.enter_context(decoder.stdout)
        LOG.info("MP4 · H.264 High (NVENC P5, QVBR %d) · 8 Bit 4:2:0", qvbr)
        LOG.debug("%r", args)
        encoder = subprocess.Popen(args, stdin=input_stream, stdout=logger, stderr=logger,
                                   cwd=backend, creationflags=NO_WINDOW)
        stack.enter_context(track_process(cancel, encoder))
        stack.callback(stop_process, encoder)
        if decoder is not None:
            input_stream.close()
        tail = b""
        previous = 0
        sample_time, sample_frame = started, 0
        setup_shown = False
        check_layout = fragmented
        while encoder.poll() is None:
            check_cancel(cancel)
            if check_layout and encoded.is_file():
                check_layout = not has_recorded_fragment(encoded, cancel)
            data = tail + progress.read(64 * 1024)
            tail = data[-256:]
            check_onnx_provider(data, method)
            if not setup_shown and b"building/loading TensorRT engine" in data:
                setup_shown = True
                report_frames(update, method, 0, total, None, "TensorRT-Engine wird vorbereitet …", approximate=not native)
            done = max((int(match[1]) for match in NVENC_PROGRESS.finditer(data)), default=0)
            if done > previous:
                if previous == 0:
                    sample_time, sample_frame = export_time(), done
                previous = done
                count = max(done, total) if total is not None else None
                report_frames(update, method, done, count, sample_time, "Video wird berechnet und kodiert …",
                              approximate=not native, start_frame=sample_frame)
            cancel.wait(0.2)
        check_cancel(cancel)
        recent = progress_log.read_bytes()
        check_onnx_provider(recent, method)
        if encoder.returncode:
            raise subprocess_error(args, recent)
        if check_layout and not (encoded.is_file() and has_recorded_fragment(encoded, cancel)):
            raise RecordingFormatError("NVEncC hat kein vollständiges MP4-Fragment geschrieben.")
        # Keep the actual encoder summary and filter in the regular export log.
        lines = recent.replace(b"\r", b"\n").splitlines()
        LOG.debug("NVEncC\n%s", b"\n".join(line for line in lines if not NVENC_PROGRESS.search(line)).decode("utf-8", "replace"))
        if decoder is None:
            return total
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
                 method, quality=DEFAULT_QUALITY, native_size=False):
    encoded = work / "nvenc.mp4"
    started = export_time()
    try:
        supported_matrix = video.matrix in ONNX_MATRICES | {None}
        full_input = video.window is None or (video.window.first == 0 and video.window.stop == video.native_frames)
        if (not video.animation_path and start == 0 and duration is None
                and video.native_frames and supported_matrix and full_input):
            try:
                frames = run_nvenc(source, video, start, duration, size, encoded, work, cancel, update, started,
                                   True, method=method, quality=quality, native_size=native_size)
            except OnnxProviderError:
                raise
            except JobError as exc:
                LOG.warning("NVDEC-Direkteingabe · %s · erneuter Versuch mit FFmpeg-Eingabe", exc)
                encoded.unlink(missing_ok=True)
            else:
                finish_export(encoded, source, video, start, frames, size, target, cancel, update, method)
                return frames
        frames = run_nvenc(source, video, start, duration, size, encoded, work, cancel, update, export_time(),
                           False, method=method, quality=quality, native_size=native_size)
        finish_export(encoded, source, video, start, frames, size, target, cancel, update, method)
        return frames
    finally:
        encoded.unlink(missing_ok=True)


def run_logged_process(args, cancel, log_path, on_line, *, on_poll=None, **options):
    LOG.debug("%r", args)
    with (log_path.open("wb") as log, log_path.open("rb") as progress,
          subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           creationflags=NO_WINDOW, **options) as process,
          track_process(cancel, process)):
        try:
            while True:
                check_cancel(cancel)
                exited = process.poll() is not None
                while line := progress.readline():
                    if not exited and not line.endswith(b"\n"):
                        progress.seek(-len(line), os.SEEK_CUR)
                        break
                    on_line(line.rstrip(b"\r\n"))
                if exited:
                    break
                if on_poll is not None:
                    on_poll(process)
                cancel.wait(0.2)
        finally:
            stop_process(process)
    check_cancel(cancel)
    output = log_path.read_bytes()
    if process.returncode:
        raise subprocess_error(args, output)
    return output


def frame_reporter(update, method, total, stage, *, approximate=False, device=GPU_DEVICE):
    previous = 0
    sample_time, sample_frame = None, 0

    def report(done):
        nonlocal previous, sample_time, sample_frame
        if done <= previous:
            return
        if sample_time is None:
            sample_time, sample_frame = export_time(), done
        previous = done
        count = max(done, total) if total is not None else None
        report_frames(update, method, done, count, sample_time, stage,
                      approximate=approximate, start_frame=sample_frame, device=device)

    return report


def run_flashvsr_ffmpeg(args, cancel, log_path, update, total, stage, *, approximate=False):
    report_export_stage(update, FLASHVSR_TURBO, stage)
    report = frame_reporter(update, FLASHVSR_TURBO, total, stage, approximate=approximate)

    def on_line(line):
        match = FFMPEG_FRAMES.fullmatch(line)
        if match:
            report(int(match[1]))

    run_logged_process(ffmpeg("-progress", "pipe:1", "-nostats", *args), cancel, log_path, on_line)


def render_flashvsr_turbo(prepared, rendered, padded_size, frames, session, update):
    python = model_python(FLASHVSR_RUNTIME / "runtime")
    worker = ROOT / "flashvsr_inference.py"
    args = [str(python), "-E", "-s", "-X", "utf8", "-u", str(worker),
            str(FLASHVSR_RUNTIME), str(MODELS / "flashvsr-plus"), tool("ffmpeg")]
    env = dict(os.environ, TRITON_CACHE_DIR=str(APP_DIR / "models" / "flashvsr-plus" / "triton-cache"))
    report = frame_reporter(update, FLASHVSR_TURBO, frames, "Video wird berechnet …")
    phases = {
        b"scalerina_flashvsr=loading": "Modell wird geladen …",
        b"scalerina_flashvsr=processing": "Video wird berechnet …",
        b"TinyDecoder complete": "Zwischenvideo wird abgeschlossen …",
    }
    done = 0

    def on_line(line):
        nonlocal done
        if line in phases:
            report_export_stage(update, FLASHVSR_TURBO, phases[line])
        # The pinned FlashVSR runner reports frames per decoded segment.
        match = re.fullmatch(rb"Decode segment \d+(?:/\d+)? .+ (\d+) output frames", line)
        if match:
            done = min(frames, done + int(match[1]))
            report(done)

    if session.process is None:
        report_export_stage(update, FLASHVSR_TURBO, "CUDA wird gestartet …")
    count = session.request(args, list(map(str, (prepared, rendered, *padded_size))), on_line,
                            cwd=FLASHVSR_RUNTIME, env=env)
    if count != frames and not (session.save_marker.exists() and 0 < count < frames):
        raise JobError("Das Modell hat nicht alle Eingabeframes ausgegeben.")
    return count


def export_flashvsr_turbo(source, video, start, duration, size, target, work, cancel, update,
                          *, session, quality=DEFAULT_QUALITY):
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
    try:
        run_flashvsr_ffmpeg(
            ("-xerror", *source_args(source, video, start), *limit, "-map", f"0:{video.stream_index}",
             "-an", "-vf", ",".join(filters), "-r", video.fps_arg, "-fps_mode", "cfr", "-c:v", "libx264rgb", "-preset", "ultrafast", "-crf", "0", prepared),
            cancel, work / "flashvsr-prepare.log", update, estimated_frames(video, start, duration),
            "Ausschnitt wird vorbereitet …", approximate=True,
        )
        report_export_stage(update, FLASHVSR_TURBO, "Vorbereiteter Ausschnitt wird geprüft …")
        _, frames = probe(prepared, cancel, count=True)
        if frames < 1:
            raise JobError("Der gewählte Ausschnitt enthält keine Frames.")
        LOG.info("FlashVSR+ Turbo · Ziel %s · ausgerichtet %d × %d · %d Frames",
                 size, padded_width, padded_height, frames)
        frames = render_flashvsr_turbo(prepared, rendered, (padded_width, padded_height), frames, session, update)
        report_export_stage(update, FLASHVSR_TURBO, "Zwischenvideo wird geprüft …")
        result, rendered_frames = probe(rendered, cancel, count=True)
        if rendered_frames != frames or (result.width, result.height) != (padded_width, padded_height):
            raise JobError("FlashVSR+ Turbo hat nicht alle Eingabeframes in der erwarteten Größe ausgegeben.")
        if video.window and frames <= video.window.warmup:
            raise Cancelled
        output_filter = (f"crop={width}:{height}:0:0,"
                         "scale=flags=accurate_rnd:in_range=pc:out_color_matrix=bt709:out_range=tv,"
                         "format=yuv420p,setsar=1,"
                         "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=limited")
        if video.window and video.window.warmup:
            output_filter += f",trim=start_frame={video.window.warmup},setpts=PTS-STARTPTS"
        LOG.info("FlashVSR+ Turbo · MP4 H.264 (libx264, CRF %d)", quality)
        run_flashvsr_ffmpeg(
            ("-xerror", "-r", video.fps_arg, "-i", rendered, "-an", "-vf", output_filter,
             "-r", video.fps_arg, "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "medium", "-crf", quality, "-profile:v", "high",
             "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
             "-color_trc", "bt709", encoded),
            cancel, work / "flashvsr-encode.log", update, frames, "MP4 wird kodiert …",
        )
        finish_export(encoded, source, video, start, frames, size, target, cancel, update, FLASHVSR_TURBO)
        report_export_stage(update, FLASHVSR_TURBO, "Zwischendateien werden entfernt …", frames=frames)
        return frames
    finally:
        for path in (prepared, rendered, encoded):
            path.unlink(missing_ok=True)


def export_video_model(source, video, start, duration, size, target, work, cancel, update, *,
                       method, session, quality=DEFAULT_QUALITY):
    width, height = size
    with tempfile.TemporaryDirectory(prefix=method + "-", dir=work) as temp:
        folder = Path(temp)
        prepared = folder / "input.mp4"
        worker_output = folder / "render"
        encoded = worker_output / prepared.name
        limit = ["-t", f"{duration:.9f}"] if duration is not None else []
        report_export_stage(update, method, "Ausschnitt wird vorbereitet …")
        filters = decode_filters(video)
        if method == RECAVSR:
            # Frame indices must refer to the prepared clip, after the fps filter.
            filters += ",scdet,metadata=mode=print:key=lavfi.scd.time:file=-"
        filters += ",scale=flags=accurate_rnd:in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24"
        metadata = capture(ffmpeg("-xerror", *source_args(source, video, start), *limit,
                                  "-map", f"0:{video.stream_index}", "-an", "-vf", filters,
                                  "-r", video.fps_arg, "-fps_mode", "cfr", "-c:v", "libx264rgb", "-preset", "ultrafast", "-crf", "0", prepared), cancel)
        report_export_stage(update, method, "Vorbereiteter Ausschnitt wird geprüft …")
        input_video, frames = probe(prepared, cancel, count=True)
        if frames < 1:
            raise JobError("Der gewählte Ausschnitt enthält keine Frames.")

        _, _, weights = video_model_paths(APP_DIR, method)
        extra = ()
        if method == RECAVSR:
            indices = map(int, re.findall(rb"(?m)^frame:[ \t]*(\d+)[ \t]+pts:", metadata))
            cuts = [index for index in indices if 0 < index < frames]
            cuts_path = folder / "scene-cuts.json"
            cuts_path.write_text(json.dumps(cuts), encoding="utf-8")
            extra = (frames, cuts_path)
        args = video_worker_command(APP_DIR, ROOT, method, "serve", weights)
        request = list(map(str, (prepared, worker_output, input_video.width, input_video.height,
                                 width, height, tool("ffmpeg"), video.fps_arg, quality,
                                 video.window.warmup if video.window else 0, *extra)))
        if session.process is None:
            report_export_stage(update, method, "CUDA wird gestartet …")
        report = frame_reporter(update, method, frames, "Video wird berechnet und kodiert …")
        phases = {
            b"scalerina_stage=loading": "Modell wird geladen …",
            b"scalerina_stage=processing": "Video wird berechnet …",
            b"scalerina_stage=encoding": "MP4 wird abgeschlossen …",
        }
        written = 0

        def on_line(line):
            nonlocal written
            if line in phases:
                report_export_stage(update, method, phases[line], frames=frames if written == frames else None)
            elif match := re.fullmatch(rb"scalerina_frames=(\d+)", line):
                written = int(match[1])
                report(written)

        completed = session.request(args, request, on_line)
        if session.save_marker.exists() and 0 < completed < frames:
            frames = completed
            written = completed  # A saved prefix is acknowledged after the encoder closes.
        if completed != frames or written != frames or not encoded.is_file():
            raise JobError("Das Modell hat nicht alle Eingabeframes ausgegeben.")
        finish_export(encoded, source, video, start, frames, size, target, cancel, update, method)
        return frames


def export_lanczos(source, video, start, duration, size, target, work, cancel, update, *, quality):
    encoded = work / "lanczos.mp4"
    limit = ["-t", f"{duration:.9f}"] if duration is not None else []
    resize = f"scale={size[0]}:{size[1]}:flags=lanczos+accurate_rnd"
    args = ffmpeg("-xerror", "-progress", "pipe:1", *source_args(source, video, start), *limit,
                  "-map", f"0:{video.stream_index}", "-an", "-vf", f"{decode_filters(video)},{resize}",
                  "-r", video.fps_arg, "-fps_mode", "cfr",
                  "-c:v", "libx264", "-preset", "medium", "-crf", quality, "-profile:v", "high",
                  "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
                  "-color_trc", "bt709", encoded)
    total = estimated_frames(video, start, duration)
    started = export_time()

    def on_line(line):
        match = FFMPEG_FRAMES.fullmatch(line)
        if match:
            done = int(match[1])
            count = max(done, total) if total is not None else None
            report_frames(update, LANCZOS, done, count, started, "MP4 wird kodiert …", approximate=True)

    report_frames(update, LANCZOS, 0, total, started, "MP4 wird kodiert …", approximate=True)
    output = run_logged_process(args, cancel, work / "lanczos.log", on_line)
    counts = FFMPEG_FRAMES.findall(output)
    if not counts or int(counts[-1]) == 0:
        raise JobError("Der gewählte Ausschnitt enthält keine Frames.")
    frames = int(counts[-1])
    finish_export(encoded, source, video, start, frames, size, target, cancel, update, LANCZOS)
    return frames


def export_onnx(source, video, start, duration, size, target, work, cancel, update, *,
               method, session, device, quality=DEFAULT_QUALITY):
    model = MODELS / "onnx" / NVENC_ONNX_MODELS[method]
    factor = METHODS[method].scale
    model_width, model_height = video.width * factor, video.height * factor
    limit = ["-t", f"{duration:.9f}"] if duration is not None else []
    rgb_filter = ("scale=flags=accurate_rnd:in_color_matrix=bt709:in_range=tv:out_range=pc,"
                  "format=rgb48le")
    decode = ffmpeg("-xerror", "-progress", "pipe:2", *source_args(source, video, start),
                    *limit, "-map", f"0:{video.stream_index}", "-an",
                    "-vf", f"{decode_filters(video)},{rgb_filter}", "-c:v", "rawvideo",
                    "-f", "rawvideo", "pipe:1")
    python = Path(sys.executable).with_name("python.exe") if WINDOWS else Path(sys.executable)
    if getattr(sys, "frozen", False):
        python = ROOT / "runtime" / "python" / "python.exe"
    infer = [str(python), "-u", str(ROOT / "cpu_inference.py"), str(model), device, str(video.width),
             str(video.height), str(model_width), str(model_height)]
    to_yuv = (f"scale={size[0]}:{size[1]}:flags=lanczos+accurate_rnd:in_range=pc:"
              "out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,"
              "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=limited")
    encoded = work / "cpu.mp4"
    encode = ffmpeg("-xerror", "-f", "rawvideo", "-pixel_format", "rgb48le", "-video_size",
                    f"{model_width}x{model_height}", "-framerate", video.fps_arg, "-i", "pipe:0",
                    "-an", "-vf", to_yuv, "-c:v", "libx264", "-preset", "medium", "-crf", quality,
                    "-profile:v", "high", "-colorspace", "bt709", "-color_range", "tv",
                    "-color_primaries", "bt709", "-color_trc", "bt709", encoded)
    total = estimated_frames(video, start, duration)
    if session.process is None:
        report_frames(update, method, 0, total, None, f"{device}-Modell wird geladen …", approximate=True,
                      device=device)
    LOG.info("MP4 · H.264 High (libx264, CRF %d) · 8 Bit 4:2:0", quality)
    report = frame_reporter(update, method, total, "Video wird berechnet und kodiert …",
                            approximate=True, device=device)

    def on_line(line):
        if line == b"scalerina_stage=processing":
            report_export_stage(update, method, "Video wird berechnet und kodiert …")
        elif match := FFMPEG_FRAMES.fullmatch(line):
            report(int(match[1]))
        elif line == b"scalerina_stage=encoding":
            report_export_stage(update, method, "MP4 wird abgeschlossen …")

    frames = session.request(infer, {"decode": list(map(str, decode)), "encode": list(map(str, encode))}, on_line)
    finish_export(encoded, source, video, start, frames, size, target, cancel, update, method)
    return frames


def commit_result(temp, output, source_stem, method, height):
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
            target = output / f"{stem}_{number:02d}_{METHODS[method].filename_label}_{height}p.mp4"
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
    if height == "1×":
        width, height = video.width, video.height
    elif height in RELATIVE_TARGETS:
        choice = height
        height = video.height * RELATIVE_TARGETS[choice]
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


def render_video(source, video, start, duration, size, result, work, cancel, update, method, quality, device, session):
    if method == LANCZOS:
        return export_lanczos(source, video, start, duration, size, result, work, cancel, update, quality=quality)
    if method == FLASHVSR_TURBO:
        return export_flashvsr_turbo(source, video, start, duration, size, result, work, cancel, update, quality=quality, session=session)
    if method in VIDEO_MODELS:
        return export_video_model(source, video, start, duration, size, result, work, cancel, update,
                                  method=method, quality=quality, session=session)
    if device in PROVIDERS:
        return export_onnx(source, video, start, duration, size, result, work, cancel, update,
                          method=method, quality=quality, session=session, device=device)
    scale = METHODS[method].scale
    return export_nvenc(source, video, start, duration, size, result, work, cancel, update,
                        method=method, native_size=size == (video.width * scale, video.height * scale),
                        quality=quality)


# Each completed part starts with its own H.264 keyframe. Both uninterrupted
# and resumed exports use the same frame grid and temporal context.
PART_FRAMES = 240
CONTEXT_FRAMES = 16
OPEN_ENDED_WINDOW = 2**60


def count_export_frames(source, video, start, duration, cancel):
    if video.native_frames and start == 0 and duration is None:
        return video.native_frames
    counting = replace(video, window=FrameWindow(start, 0, OPEN_ENDED_WINDOW))
    limit = ["-t", f"{duration:.9f}"] if duration is not None else []
    progress = capture(ffmpeg("-xerror", "-progress", "pipe:1", *source_args(source, counting, start),
                              "-map", f"0:{video.stream_index}", "-an", "-vf", window_timing(counting),
                              *limit, "-fps_mode", "passthrough", "-f", "null", "-"), cancel)
    counts = FFMPEG_FRAMES.findall(progress)
    if not counts or not int(counts[-1]):
        raise JobError("Der gewählte Ausschnitt enthält keine Frames.")
    return int(counts[-1])


def write_part_state(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(path)


def initial_decode_delay(part, fps, cancel):
    # B-frame encoders can use fewer reorder frames in a short last part.
    # Keep presentation times and build a single, regular decode clock.
    data = json.loads(capture([tool("ffprobe"), "-v", "error", "-of", "json", "-select_streams", "v:0",
                               "-read_intervals", "%+#1", "-show_packets", "-show_streams",
                               "-show_entries", "packet=dts:stream=time_base,start_pts", "-i", str(part)], cancel))
    first = int(data["packets"][0]["dts"])
    stream = data["streams"][0]
    # Fragmented MP4 files can shift both clocks forward so the first DTS is zero.
    return max(0, round((int(stream.get("start_pts", 0)) - first) * Fraction(stream["time_base"]) * fps))


def mp4_boxes(path, cancel):
    """Yield the type and end offset of each top-level box; None means unfinished."""
    size = path.stat().st_size
    with path.open("rb") as file:
        while file.tell() + 8 <= size:
            check_cancel(cancel)
            start = file.tell()
            length, kind = unpack(">I4s", file.read(8))
            if length == 1:
                if start + 16 > size:
                    break
                length, = unpack(">Q", file.read(8))
            if length < file.tell() - start or start + length > size:
                yield kind, None
                break
            yield kind, start + length
            file.seek(start + length)


def has_recorded_fragment(path, cancel):
    header = fragment = False
    for kind, end in mp4_boxes(path, cancel):
        if kind == b"moov":
            header = end is not None
        elif kind == b"moof":
            fragment = header and end is not None
        elif kind == b"mdat":
            if not fragment:
                raise RecordingFormatError("NVEncC schreibt keine fortsetzbaren MP4-Fragmente.")
            if end is not None:
                LOG.info("Erstes vollständiges NVIDIA-MP4-Fragment bei %d Bytes.", end)
                return True
    return False


def recover_recording(path, cancel):
    header = pending = regular_data = data_first = False
    last_fragment = 0
    for kind, end in mp4_boxes(path, cancel):
        if kind == b"moov" and end is not None:
            header = True
        elif kind == b"moof":
            pending = header
        elif kind == b"mdat":
            if pending and end is not None:
                last_fragment = end
            elif not pending:
                data_first |= not header
                regular_data |= end is not None
            pending = False
    if last_fragment:
        if last_fragment < path.stat().st_size:
            with path.open("r+b") as file:
                file.truncate(last_fragment)
        return True
    if regular_data and header:
        return True  # A fully finalized recording from an earlier preview.
    if data_first:
        backup = path.with_suffix(f".{time.time_ns()}.incomplete")
        path.rename(backup)
        LOG.warning("Ältere NVIDIA-Aufnahme ohne MP4-Index aufbewahrt: %s", backup)
    else:
        path.unlink()
    return False


def count_recording(path, size, cancel):
    info, frames = probe(path, cancel, count=True)
    if not frames or (info.width, info.height) != size:
        raise JobError("Eine NVIDIA-Zwischendatei hat ungültige Ausgabedaten.")
    return frames


def recover_nvenc_recordings(checkpoint, size, cancel):
    files = sorted(checkpoint.glob("nvenc-*.mp4"))
    recordings = []
    for index, part in enumerate(files):
        if part.name != f"nvenc-{index:08d}.mp4":
            raise JobError("Die gespeicherten NVIDIA-Zwischendateien sind unvollständig.")
        if index == len(files) - 1 and not recover_recording(part, cancel):
            break
        recordings.append((part, count_recording(part, size, cancel)))
    return recordings


def render_nvenc_recording(source, video, start, duration, size, target, work, cancel, update,
                           method, quality, checkpoint):
    checkpoint.mkdir(parents=True, exist_ok=True)
    manifest = checkpoint / "nvenc.json"
    stat = source.stat()
    identity = [1, str(source.resolve()), stat.st_size, stat.st_mtime_ns, start, duration, video.fps_arg,
                repr(video.geometry), list(size), method, quality]
    native = (not video.animation_path and start == 0 and duration is None and bool(video.native_frames)
              and video.matrix in ONNX_MATRICES | {None})
    if anim.is_sequence(source):
        identity.append([list(item) for item in anim.sequence_stamp(source)])
    if manifest.is_file():
        state = json.loads(manifest.read_text(encoding="utf-8"))
        if state["source"] != identity:
            raise JobError("Quelle oder Einstellungen des gespeicherten Auftrags haben sich geändert.")
    else:
        state = {"source": identity, "native": native, "seconds": 0.0, "frames": None}
        write_part_state(manifest, state)

    saved = recover_nvenc_recordings(checkpoint, size, cancel)
    first = sum(frames for _, frames in saved)
    total = state["frames"]
    if first and total is None:
        total = count_export_frames(source, video, start, duration, cancel)
    if total is not None and first > total:
        raise JobError("Die gespeicherten NVIDIA-Zwischendateien enthalten zu viele Frames.")
    encoded = checkpoint / f"nvenc-{len(saved):08d}.mp4"
    previous_seconds = state["seconds"] if first else 0.0

    def render(native_input):
        started = export_time()
        section = video if native_input and first == 0 else replace(
            video, window=FrameWindow(start, first, total if total is not None else OPEN_ENDED_WINDOW))
        scale = METHODS[method].scale
        sample_time, sample_frame = None, first

        def progress(done, _count, _message, _remaining, stage):
            nonlocal sample_time, sample_frame
            if done and sample_time is None:
                sample_time, sample_frame = export_time(), first + done
            report_frames(update, method, first + done, total, sample_time, stage, start_frame=sample_frame)

        try:
            return run_nvenc(source, section, start, duration if first == 0 else None, size,
                             encoded, work, cancel, progress if first else update, started, native_input, method=method,
                             quality=quality, native_size=size == (video.width * scale, video.height * scale),
                             fragmented=True)
        finally:
            state["seconds"] += export_time() - started
            write_part_state(manifest, state)

    if total is None or first < total:
        try:
            written = render(state["native"])
        except (OnnxProviderError, RecordingFormatError):
            raise
        except JobError as exc:
            if not state["native"] or first:
                raise
            LOG.warning("NVDEC-Direkteingabe · %s · erneuter Versuch mit FFmpeg-Eingabe", exc)
            encoded.unlink(missing_ok=True)
            state["native"] = False
            write_part_state(manifest, state)
            written = render(False)
        if total is not None and written != total - first:
            raise JobError(f"Exportprüfung fehlgeschlagen: {written} statt {total - first} Frames.")
        total = first + written
        state["frames"] = total
        write_part_state(manifest, state)
        if not saved:
            finish_export(encoded, source, video, start, total, size, target, cancel, update, method)
            return total, previous_seconds
        if count_recording(encoded, size, cancel) != written:
            raise JobError("Die neue NVIDIA-Zwischendatei enthält nicht alle verarbeiteten Frames.")
        saved.append((encoded, written))

    if len(saved) == 1:
        finish_export(saved[0][0], source, video, start, total, size, target, cancel, update, method)
        return total, previous_seconds
    listing = checkpoint / "parts.ffconcat"
    offset = 0
    with listing.open("w", encoding="ascii") as file:
        for part, frames in saved:
            length_us = round((offset + frames) * 1_000_000 / video.fps) - round(offset * 1_000_000 / video.fps)
            file.write(f"file {part.name}\nduration {length_us / 1_000_000:.6f}\n")
            offset += frames
    period = f"{video.fps.denominator}/{video.fps.numerator}/TB"
    delay = max(initial_decode_delay(part, video.fps, cancel) for part, _ in saved)
    clock = f"setts=pts=PTS:dts=round((N-{delay})*{period}):duration=round({period})"
    finish_export(listing, source, video, start, total, size, target, cancel, update, method, concat_clock=clock)
    return total, previous_seconds


def render_checked_parts(source, video, start, duration, size, target, work, cancel, update,
                         method, quality, device, checkpoint, session):
    checkpoint.mkdir(parents=True, exist_ok=True)
    manifest = checkpoint / "parts.json"
    stat = source.stat()
    identity = [1, str(source.resolve()), stat.st_size, stat.st_mtime_ns, start, duration, video.fps_arg,
                repr(video.geometry), list(size), method, quality, device, PART_FRAMES, CONTEXT_FRAMES]
    if anim.is_sequence(source):
        identity.append([list(item) for item in anim.sequence_stamp(source)])
    if manifest.is_file():
        state = json.loads(manifest.read_text(encoding="utf-8"))
        if state["source"] != identity:
            raise JobError("Quelle oder Einstellungen des gespeicherten Auftrags haben sich geändert.")
    else:
        report_export_stage(update, method, "Bildfolge wird geprüft …")
        count = count_export_frames(source, video, start, duration, cancel)
        state = {"source": identity, "frames": count, "parts": []}
        write_part_state(manifest, state)

    total = state["frames"]
    parts = state["parts"]
    temporal = method == FLASHVSR_TURBO or method in VIDEO_MODELS

    def report_progress(done, fps, stage="Wird verarbeitet …"):
        backend = "x264" if method == LANCZOS else device
        label = f"{backend} · {stage} · {done} / {total} Frames"
        if fps:
            label += f" · {format_fps(fps)}"
        remaining = (total - done) / fps if fps and done < total else None
        update(done, total, label, remaining, stage)

    previous_seconds = 0.0
    compute_seconds = 0.0
    concat = []
    index = first = 0
    while first < total:
        check_cancel(cancel)
        stop = min(total, first + PART_FRAMES)
        name = f"part-{index:08d}.mp4"
        part = checkpoint / name
        saved = parts[index] if index < len(parts) else None
        if saved and "frames" in saved:
            if not isinstance(saved["frames"], int) or not 0 < saved["frames"] <= stop - first:
                raise JobError("Ungültige Bildanzahl im gespeicherten Auftrag.")
            stop = first + saved["frames"]
        if saved and part.is_file() and file_sha256(part, cancel) == saved["sha256"]:
            previous_seconds += saved["seconds"]
            compute_seconds += saved.get("compute_seconds", saved["seconds"])
        else:
            started = export_time()
            warmup = min(first, CONTEXT_FRAMES) if temporal else 0
            window = FrameWindow(start, first - warmup, stop, warmup)
            section = replace(video, window=window)
            visible = first
            fps = first / compute_seconds if compute_seconds > 0 else 0
            compute_start = None
            section_time = 0.0

            def progress(done, count, _message, _seconds=None, stage="Wird verarbeitet …"):
                nonlocal visible, fps, compute_start, section_time
                computing = (stage in ("Video wird berechnet …", "Video wird berechnet und kodiert …")
                             or method == LANCZOS and stage == "MP4 wird kodiert …")
                if computing:
                    now = export_time()
                    if compute_start is None:
                        compute_start = now
                    if done and count:
                        visible = max(visible, min(stop, first + max(0, done - warmup)))
                        section_time = now - compute_start
                        elapsed = compute_seconds + section_time
                        if elapsed >= 0.2 and visible:
                            fps = visible / elapsed
                if first and stage in ("Ausschnitt wird vorbereitet …", "Vorbereiteter Ausschnitt wird geprüft …",
                                       "CUDA wird gestartet …", "FFmpeg-Eingabe", "NVDEC"):
                    stage = "Wird verarbeitet …"
                report_progress(visible, fps, stage)

            pending = work / "part.mp4"
            scope = cancel.save_window(session.save_marker) if isinstance(cancel, ExportControl) else nullcontext()
            with scope:
                written = render_video(source, section, start, None, size, pending, work, cancel,
                                       progress, method, quality, device, session)
                if session.save_marker.exists() and warmup < written < stop - first + warmup:
                    if saved:
                        del parts[index + 1:]
                    stop = first + written - warmup
                if written != stop - first + warmup:
                    raise JobError(f"Exportprüfung fehlgeschlagen: {written} statt {stop - first + warmup} Frames.")
                pending.replace(part)
                record = {"frames": stop - first, "sha256": file_sha256(part, cancel),
                          "delay": initial_decode_delay(part, video.fps, cancel), "seconds": export_time() - started}
                record["compute_seconds"] = max(section_time, 0.0)
                compute_seconds += record["compute_seconds"]
                parts[index:index + 1] = [record]
                write_part_state(manifest, state)
            check_cancel(cancel)
        # Use cumulative boundaries to avoid rounding drift over long exports.
        length_us = round(stop * 1_000_000 / video.fps) - round(first * 1_000_000 / video.fps)
        concat.extend((f"file {name}", f"duration {length_us / 1_000_000:.6f}"))
        report_progress(stop, stop / compute_seconds if compute_seconds > 0 else 0)
        first = stop
        index += 1

    if len(parts) == 1:
        finish_export(part, source, video, start, total, size, target, cancel, update, method)
        return total, previous_seconds
    listing = checkpoint / "parts.ffconcat"
    listing.write_text("\n".join(concat) + "\n", encoding="ascii")
    period = f"{video.fps.denominator}/{video.fps.numerator}/TB"
    delay = max(part["delay"] for part in parts)
    clock = f"setts=pts=PTS:dts=round((N-{delay})*{period}):duration=round({period})"
    finish_export(listing, source, video, start, total, size, target, cancel, update, method, concat_clock=clock)
    return total, previous_seconds


def run_job(source, output, methods, height, start, duration, cancel, update, on_start, on_result,
            media=None, *, quality=DEFAULT_QUALITY, framing=None, device=GPU_DEVICE, checkpoint=None):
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
    if device != GPU_DEVICE and device not in PROVIDERS:
        raise JobError("Bitte ein gültiges Verarbeitungsgerät auswählen.")
    video, size = media or inspect_export(source, height, start, duration, cancel, framing=framing)
    # VFR metadata can differ from the final frame grid. Only explicit cuts
    # need sample-accurate trimming and re-encoding of compatible AAC tracks.
    if start or duration is not None:
        video = replace(video, copy_audio=False)
    export_fps = ffmpeg_frame_rate(video.fps)
    if export_fps != video.fps:
        LOG.info("Eingangsbildrate %s fps · Exportbildrate %s fps", video.fps_arg, export_fps)
        video = replace(video, fps=export_fps, native_frames=None)
    if video.variable_fps:
        LOG.info("Variable Eingangsbildrate · konstante Ausgabe mit %s fps", video.fps_arg)
    if video.geometry:
        LOG.info("Seitenverhältnis %s · vorbereitet %d × %d px · Beschnitt %s",
                 video.geometry.ratio, video.width, video.height, video.geometry.crop or "ohne")
    output.mkdir(parents=True, exist_ok=True)
    with animation_source(source, cancel) as actual, tempfile.TemporaryDirectory(prefix=".scalerina-", dir=output) as tmp:
        if actual != source:
            video = replace(video, animation_path=actual)
        work = Path(tmp).resolve()
        result = work / "result.mp4"
        for method in methods:
            check_cancel(cancel)
            started = export_time()
            on_start(method)
            try:
                scale = METHODS[method].scale
                if method == LANCZOS:
                    LOG.info("Lanczos · %d × %d → %d × %d px", video.width, video.height, *size)
                elif method == FLASHVSR_TURBO or method in VIDEO_MODELS:
                    LOG.info("%s · %d × %d → %d × %d px",
                             model_name(method, device), video.width, video.height, *size)
                else:
                    LOG.info("%s · %d × %d → %d × %d → %d × %d px",
                             model_name(method, device), video.width, video.height,
                             video.width * scale, video.height * scale, *size)
                previous_seconds = 0.0
                with WorkerSession(work, cancel, check_cancel, track_process, stop_process, NO_WINDOW) as session:
                    if checkpoint is None:
                        frames = render_video(source, video, start, duration, size, result, work, cancel,
                                              update, method, quality, device, session)
                    else:
                        parts = checkpoint if len(methods) == 1 else checkpoint / method
                        if device == GPU_DEVICE and method in NVENC_ONNX_MODELS and not (parts / "parts.json").is_file():
                            frames, previous_seconds = render_nvenc_recording(
                                source, video, start, duration, size, result, work, cancel, update,
                                method, quality, parts)
                        else:
                            frames, previous_seconds = render_checked_parts(
                                source, video, start, duration, size, result, work, cancel, update,
                                method, quality, device, parts, session)
                report_export_stage(update, method, "Ausgabedatei wird abgelegt …", frames=frames)
                stem = source.parent.name if anim.is_sequence(source) else source.stem
                dest = commit_result(result, output, stem, method, size[1])
            except (JobError, OSError, ValueError, WorkerError) as exc:
                LOG.exception("Modell %s", method)
                on_result(ModelResult(method, None, export_time() - started, str(exc)))
            else:
                elapsed = previous_seconds + export_time() - started
                throughput = frames / elapsed
                LOG.info("%s · %d Frames · %.2f s · %.2f Export-FPS · %.2f× Echtzeit",
                         model_name(method, device), frames, elapsed, throughput, throughput / video.fps)
                on_result(ModelResult(method, dest, elapsed, fps=throughput))
            finally:
                result.unlink(missing_ok=True)
