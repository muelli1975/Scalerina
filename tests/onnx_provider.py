"""Exercise the actual optional provider and compare its output with the CPU graph."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from zipfile import ZipFile

import numpy as np

src = Path(__file__).resolve().parents[1] / "src/scalerina"
sys.path.insert(0, str(src))
from cpu_inference import load_model
from setup_backend import ONNX_WEIGHTS, install_onnx_backend


def render(device, model, output):
    session, pixel_input, pixel_output = load_model(str(model), device)
    for height, width in ((32, 48), (48, 64)):
        pixels = np.random.default_rng(42).random((1, 3, height, width), dtype=np.float32)
        frames, = session.run([pixel_output], {pixel_input: pixels})
        assert frames.shape == (1, 3, height * 4, width * 4)
        np.save(output / f"{device}-{height}.npy", frames)


if len(sys.argv) == 4:
    try:
        render(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
    except RuntimeError as exc:
        if sys.argv[1] == "DirectML" and "No devices detected that match the filter criteria" in str(exc):
            print("::notice::No DirectML adapter on this runner. Verified rejection; GPU image comparison skipped.")
            sys.exit(77)
        raise
else:
    device = sys.argv[1]
    if device == "DirectML":
        install_onnx_backend(device, Event(), lambda *_: None)
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        weight = ONNX_WEIGHTS["nomos_strong"]
        with ZipFile(sys.argv[2]) as archive:
            model = Path(archive.extract(weight.path, folder))
        assert sha256(model.read_bytes()).hexdigest() == weight.sha256
        for provider in ("CPU", device):
            result = subprocess.run([sys.executable, __file__, provider, str(model), str(folder)])
            if result.returncode == 77 and provider == "DirectML":
                sys.exit(0)
            result.check_returncode()
        for height in (32, 48):
            cpu = np.load(folder / f"CPU-{height}.npy")
            result = np.load(folder / f"{device}-{height}.npy")
            error = np.abs(result - cpu)
            print(f"{device}, {height}px input: mean error {error.mean():.6f}, max {error.max():.6f}")
            assert np.isfinite(result).all() and error.mean() < 0.003 and error.max() < 0.03
