"""Exercise the genuine CPU export using a short synthetic video on CI."""
from fractions import Fraction
from pathlib import Path
import logging
import sys
import tempfile
import threading

source_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(source_path))

from engine import capture, ffmpeg, probe, run_job
from setup_backend import install_ffmpeg, provision
from workflows import CPU_DEVICE, METHODS


def main():
    logging.basicConfig(level=logging.DEBUG)
    cancel = threading.Event()
    methods = tuple(sys.argv[2:]) or ("purephoto",)
    count = 15
    fps = Fraction(30000, 1001)
    install_ffmpeg(cancel, print)
    provision(methods, cancel, print, device=CPU_DEVICE)

    with tempfile.TemporaryDirectory(prefix="scalerina-ci-") as folder:
        root = Path(folder)
        source = root / "moving-test.mp4"
        capture(ffmpeg(
            "-f", "lavfi", "-i", f"testsrc2=size=96x64:rate={fps}",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=1",
            "-frames:v", str(count), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", source,
        ), cancel)
        for method in methods:
            results = []
            scale = METHODS[method].scale
            run_job(source, root / "output", (method,), f"{scale}×", 0, None, cancel, print,
                    print, results.append, device=CPU_DEVICE)
            if len(results) != 1 or results[0].output is None:
                raise AssertionError(results)
            output, actual_count = probe(results[0].output, cancel, count=True)
            assert (output.width, output.height) == (96 * scale, 64 * scale), output
            assert output.fps == fps, output
            assert actual_count == count, actual_count
            assert output.audio, output
            print(f"CPU export verified for {method}: {actual_count} frames at {fps} fps with audio.")


if __name__ == "__main__":
    main()
