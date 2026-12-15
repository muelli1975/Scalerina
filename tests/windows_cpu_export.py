"""Exercise CPU exports and check the NVIDIA command and progress display on CI."""
from fractions import Fraction
from dataclasses import replace
from pathlib import Path
import logging
import subprocess
import time
import sys
import tempfile
import threading
from unittest.mock import Mock, patch

source_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(source_path))

import engine
from framing import Framing, drag_crop
from engine import prepare_video, decode_filters, output_size, second_pass_available
from engine import FrameWindow, QUALITY_LEVELS, capture, ffmpeg, probe, report_frames, run_job, run_nvenc
from setup_backend import provision
from workflows import CPU_DEVICE, LANCZOS, METHODS, NVENC_ONNX_TWO_PASS_MODELS


def verify_nvenc_quality(source, work, cancel):
    video = probe(source, cancel)
    encoder = Mock(returncode=0)
    encoder.poll.return_value = 0
    expected = {"Sehr hoch": "22", "Hoch": "24", "Ausgewogen": "26", "Kompakt": "30"}
    for label, qvbr in expected.items():
        with patch("engine.subprocess.Popen", return_value=encoder) as launch:
            run_nvenc(source, video, 0, None, (384, 256), work / "gpu.mp4", work,
                      cancel, lambda *_: None, 0, True, method="purephoto",
                      quality=QUALITY_LEVELS[label], native_size=True)
        args = launch.call_args.args[0]
        assert args[args.index("--qvbr") + 1] == qvbr, (label, args)
        assert args[args.index("--preset") + 1] == "p5", args
        assert "--trim" not in args and args[args.index("--avsync") + 1] == "forcecfr"
    # The mock encoder exits immediately. Supply a real fragmented output for
    # the final checkpoint check that also runs on short, completed exports.
    recording = work / "gpu.mp4"
    capture(ffmpeg("-i", source, "-map", "0:v:0", "-c", "copy", "-movflags",
                   "+frag_keyframe+empty_moov+default_base_moof", recording), cancel)
    with patch("engine.subprocess.Popen", return_value=encoder) as launch:
        resumed = replace(video, window=FrameWindow(0, 3, video.native_frames))
        frames = run_nvenc(source, resumed, 0, None, (384, 256), recording, work,
                           cancel, Mock(), 0, True, method="nomos_strong", fragmented=True)
    args = launch.call_args.args[0]
    assert "--avhw" in args and args[args.index("--trim") + 1] == "3:0"
    assert "--avsync" not in args and "forcecfr" not in args
    assert args[args.index("--fps") + 1] == video.fps_arg
    assert "--no-mp4opt" in args and args[args.index("--output-buf") + 1] == "0"
    assert args[args.index("--mux-option") + 1].startswith("movflags:+frag_keyframe+empty_moov+")
    assert frames == video.native_frames - 3
    print("NVENC command verified for all four quality levels.")


def verify_progress():
    update = Mock()
    with patch("engine.time.monotonic", return_value=100):
        for device in (None, CPU_DEVICE):
            options = {"device": device} if device else {}
            report_frames(update, "purephoto", 25, 100, 90, start_frame=5, **options)
            done, total, label, remaining, stage = update.call_args.args
            assert (done, total, remaining) == (25, 100, 37.5), update.call_args
            assert stage == "Wird verarbeitet …"
            assert "2,0 FPS" in label, label
        report_frames(update, "purephoto", 0, 100, None)
        assert "FPS" not in update.call_args.args[2], update.call_args
    print("FPS and remaining-time calculation verified.")


def verify_resized_crop(source, root, cancel):
    video = probe(source, cancel)
    full = (96, 64, 0, 0)
    rect = drag_crop(full, "w", 8, 0, 96, 64, None)
    assert rect == (88, 64, 8, 0)
    rect = drag_crop(rect, "se", -4, -8, 96, 64, None)
    assert rect == (84, 56, 8, 0)
    prepared = prepare_video(video, Framing(crop=rect))
    assert prepared.native_frames is None and "crop=84:56:8:0" in decode_filters(prepared)
    assert output_size(prepared, "4×") == (336, 224)
    assert second_pass_available(prepared, (360, 240), "purephoto")
    assert not second_pass_available(video, (360, 240), "purephoto")
    results = []
    run_job(source, root / "crop-output", ("purephoto",), "4×", 0, None, cancel,
            print, print, results.append, device=CPU_DEVICE, framing=Framing(crop=rect))
    result, count = probe(results[0].output, cancel, count=True)
    assert (result.width, result.height, count, result.audio) == (336, 224, 15, True)
    # Pull the same source pixels through the FFmpeg filter used by both devices.
    def decoded(frame):
        return capture(ffmpeg("-i", source, "-frames:v", "1", "-vf", decode_filters(frame),
                              "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"), cancel)
    original, cropped = decoded(video), decoded(prepared)
    assert cropped[:84 * 56] == b"".join(original[y*96+8:y*96+92] for y in range(56))
    fixed = drag_crop((80, 60, 8, 2), "se", -16, -12, 96, 64, Fraction(4, 3))
    assert fixed == (64, 48, 8, 2)
    print("Resized crop verified for decoded pixels, export dimensions, audio and second pass.")


def verify_precise_source_rate(root, cancel):
    source_fps = Fraction(391486725, 13065917)
    export_fps = Fraction(872656, 29125)
    source = root / "large-rate-fraction.mp4"
    count = 15
    # Mux with a finer clock to reproduce the source fraction. FFmpeg rounds
    # each timestamp back to the precise source period for this short clip.
    capture(ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=size=96x64:rate={export_fps}",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=1",
        "-frames:v", str(count), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-video_track_timescale", source_fps.numerator, "-c:a", "aac", "-shortest", source,
    ), cancel)
    video, input_count = probe(source, cancel, count=True)
    assert (video.fps, input_count, video.audio) == (source_fps, count, True)
    results = []
    run_job(source, root / "precise-rate-output", ("pulse_fast",), "2×", 0, None, cancel,
            print, print, results.append, device=CPU_DEVICE)
    assert results[0].output is not None, results
    exported, actual_count = probe(results[0].output, cancel, count=True)
    assert (exported.fps, actual_count, exported.audio) == (export_fps, count, True), exported
    assert (exported.width, exported.height) == (192, 128), exported
    print(f"CPU PULSE export verified for {source_fps} fps source: {actual_count} frames at {exported.fps} fps with audio.")


def verify_cpu_exports(root, methods, cancel, *, width, height, count, second_pass=False):
    fps = Fraction(30000, 1001)
    source = root / ("moving-two-pass.mp4" if second_pass else "moving-single-pass.mp4")
    capture(ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}",
        "-f", "lavfi", "-i", f"sine=frequency=880:sample_rate=48000:duration={float((count + 2) / fps):.9f}",
        "-frames:v", str(count), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", source,
    ), cancel)
    _, source_count = probe(source, cancel, count=True)
    assert source_count == count, (source_count, count)
    approve_downloads = Mock(side_effect=AssertionError("Bundled CPU models must run offline"))
    provision(methods, cancel, print, device=CPU_DEVICE, second_pass=second_pass,
              approve_downloads=approve_downloads)
    approve_downloads.assert_not_called()
    if not second_pass:
        verify_nvenc_quality(source, root, cancel)
        if "purephoto" in methods:
            verify_resized_crop(source, root, cancel)
    for method in methods:
        results = []
        scale = 2 if method == LANCZOS else METHODS[method].scale
        factor = scale ** 2 if second_pass else scale
        target = height * factor if second_pass else f"{scale}×"
        run_job(source, root / "output", (method,), target, 0, None, cancel, print,
                print, results.append, device=CPU_DEVICE, second_pass=second_pass)
        if len(results) != 1 or results[0].output is None:
            raise AssertionError(results)
        output, actual_count = probe(results[0].output, cancel, count=True)
        assert (output.width, output.height) == (width * factor, height * factor), output
        assert output.fps == fps, output
        assert actual_count == count, actual_count
        assert output.audio, output
        mode = "two-pass" if second_pass else "single-pass"
        print(f"CPU {mode} export verified for {method}: {actual_count} frames at {fps} fps with audio.")


def verify_probe_timeout(root):
    # Exercise the actual probe path and child-process cleanup, without relying
    # on a particular damaged video or ffprobe version to reproduce the hang.
    source = root / "probe-cfr.mp4"
    variable = root / "probe-vfr.mp4"
    for path, options in ((source, ()), (variable, ("-vf", "select='not(eq(mod(n,10),3))'", "-fps_mode", "vfr"))):
        capture(ffmpeg("-f", "lavfi", "-i", "color=size=128x72:rate=30:duration=6",
                       *options, "-c:v", "libx264", path), threading.Event())
    originals = {path: path.read_bytes() for path in (source, variable)}
    assert not probe(source, threading.Event(), check_timing=True).variable_fps
    vfr = probe(variable, threading.Event(), check_timing=True)
    assert vfr.variable_fps and vfr.native_frames is None

    real_popen = subprocess.Popen
    for stall_at in (0, 1, 2):
        processes = []
        samples = 0
        cancel = engine.ExportControl(lambda _: None)

        def launch(args, **kwargs):
            nonlocal samples
            timing = "-read_intervals" in args
            if timing:
                samples += 1
            if (stall_at == 0 and "-show_format" in args) or (timing and samples == stall_at):
                process = real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
                processes.append(process)
                return process
            return real_popen(args, **kwargs)

        # The watchdog makes the regression fail instead of hanging the CI
        # runner when the timeout is missing. It is not the expected exit.
        watchdog = threading.Timer(15, cancel.set)
        watchdog.start()
        try:
            with (patch.object(engine, "PROBE_TIMEOUT_SECONDS", 2),
                  patch.object(engine.subprocess, "Popen", side_effect=launch)):
                try:
                    probe(source, cancel, check_timing=True)
                except engine.JobError as exc:
                    assert str(exc) == "ffprobe: Zeitlimit der Analyse überschritten.", exc
                else:
                    raise AssertionError("A stalled probe must fail")
                assert len(processes) == 1 and processes[0].poll() is not None
                assert not cancel.processes and not cancel.is_set()
        finally:
            watchdog.cancel()
            watchdog.join()
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    # Deliberate pauses are excluded from the deadline. The clock test does not
    # depend on OS scheduling of suspended children.
    events = []
    def notify(name):
        events.append(name)
        if name == "paused":
            time.sleep(1.25)
            cancel.resume()

    cancel = engine.ExportControl(notify)
    cancel.pause()
    pause_token = engine.paused_time.set(0.0)
    try:
        with patch.object(engine.ExportControl, "suspend"):
            assert capture([sys.executable, "-c", "print('ok')"], cancel, timeout=1).strip() == b"ok"
        assert events == ["paused", "resumed"] and not cancel.processes
    finally:
        engine.paused_time.reset(pause_token)

    cancel = engine.ExportControl(lambda _: None)
    timer = threading.Timer(0.25, cancel.set)
    timer.start()
    try:
        try:
            capture([sys.executable, "-c", "import time; time.sleep(30)"], cancel, timeout=10)
        except engine.Cancelled:
            pass
        else:
            raise AssertionError("Cancellation must still work")
        assert not cancel.processes
    finally:
        timer.cancel()
        timer.join()

    # Full packet counting and other capture users retain their previous
    # behavior, including operations that exceed the short probe deadline.
    with patch.object(engine, "PROBE_TIMEOUT_SECONDS", 0.1):
        assert capture([sys.executable, "-c", "import time; time.sleep(0.3); print('ok')"],
                       threading.Event()).strip() == b"ok"
        with patch.object(engine, "capture", wraps=engine.capture) as captured:
            _, frames = probe(source, threading.Event(), count=True)
            assert frames == 180
            assert captured.call_args.kwargs.get("timeout") is None
    assert all(path.read_bytes() == original for path, original in originals.items())
    print("Verified probe timeouts, VFR/CFR, process cleanup, pause, cancel and packet counting.")


def main():
    logging.basicConfig(level=logging.DEBUG)
    cancel = threading.Event()
    two_pass = sys.argv[2:3] == ["--two-pass"]
    methods = tuple(sys.argv[3 if two_pass else 2:]) or ("purephoto",)
    verify_progress()

    with tempfile.TemporaryDirectory(prefix="scalerina-ci-") as folder:
        root = Path(folder)
        verify_probe_timeout(root)
        restoration = tuple(method for method in methods if method != LANCZOS and METHODS[method].scale == 1)
        upscaling = tuple(method for method in methods if method not in restoration)
        if upscaling:
            verify_cpu_exports(root, upscaling, cancel, width=96, height=64, count=15)
        if restoration:
            # DRUNet must return the exact frame size even when its internal
            # dimensions need padding to a multiple of eight.
            verify_cpu_exports(root, restoration, cancel, width=98, height=66, count=5)
        if "pulse_fast" in methods:
            verify_precise_source_rate(root, cancel)
        if two_pass:
            supported = tuple(method for method in methods if method in NVENC_ONNX_TWO_PASS_MODELS)
            if supported:
                verify_cpu_exports(root, supported, cancel, width=32, height=32, count=2, second_pass=True)


if __name__ == "__main__":
    main()
