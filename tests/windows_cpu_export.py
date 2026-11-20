"""Exercise CPU exports and check the NVIDIA command and progress display on CI."""
from fractions import Fraction
from pathlib import Path
import logging
import sys
import tempfile
import threading
from unittest.mock import Mock, patch

source_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(source_path))

from engine import QUALITY_LEVELS, capture, ffmpeg, probe, report_frames, run_job, run_nvenc
from setup_backend import install_ffmpeg, provision
from workflows import CPU_DEVICE, METHODS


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
    print("NVENC command verified for all four quality levels.")


def verify_progress():
    update = Mock()
    with patch("engine.time.monotonic", return_value=100):
        for device in (None, CPU_DEVICE):
            options = {"device": device} if device else {}
            report_frames(update, "purephoto", 25, 100, 90, start_frame=5, **options)
            done, total, label, remaining = update.call_args.args
            assert (done, total, remaining) == (25, 100, 37.5), update.call_args
            assert "2,0 FPS" in label, label
        report_frames(update, "purephoto", 0, 100, None)
        assert "FPS" not in update.call_args.args[2], update.call_args
    print("FPS and remaining-time calculation verified.")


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
    provision(methods, cancel, print, device=CPU_DEVICE, second_pass=second_pass)
    if not second_pass:
        verify_nvenc_quality(source, root, cancel)
    for method in methods:
        results = []
        scale = METHODS[method].scale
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


def verify_temporal_context():
    import numpy as np
    from realbasicvsr import Network, restore_window

    model = Network(source_path / "bundled_models" / "realbasicvsr", CPU_DEVICE)
    rng = np.random.default_rng(2026)
    center = rng.random((1, 3, 66, 68), dtype=np.float32)
    neighbor = np.roll(center, 1, axis=3)
    reference, = restore_window(model, [center, center, center], 1, 2)
    for frames in ([neighbor, center, center], [center, center, neighbor]):
        changed, = restore_window(model, frames, 1, 2)
        assert float(np.abs(changed - reference).max()) > 1e-4
    print("RealBasicVSR center frame responds to both previous and following frames.")


def main():
    logging.basicConfig(level=logging.DEBUG)
    cancel = threading.Event()
    two_pass = sys.argv[2:3] == ["--two-pass"]
    methods = tuple(sys.argv[3 if two_pass else 2:]) or ("purephoto",)
    verify_progress()
    install_ffmpeg(cancel, print)

    with tempfile.TemporaryDirectory(prefix="scalerina-ci-") as folder:
        root = Path(folder)
        verify_cpu_exports(root, methods, cancel, width=96, height=64, count=15)
        if "realbasicvsr" in methods:
            verify_temporal_context()
            assert b"h264_nvenc" in capture(ffmpeg("-encoders"), cancel)
            # Cross a temporal window boundary and also exercise a real 240p input.
            verify_cpu_exports(root, ("realbasicvsr",), cancel, width=68, height=66, count=31)
            verify_cpu_exports(root, ("realbasicvsr",), cancel, width=320, height=240, count=3)
        if two_pass:
            verify_cpu_exports(root, methods, cancel, width=32, height=32, count=2, second_pass=True)


if __name__ == "__main__":
    main()
