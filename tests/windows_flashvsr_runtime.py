"""Install the official Turbo runtime into the extracted app without downloading the model weights."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

internal = Path(sys.argv[1])
sys.path.insert(0, str(internal))
import setup_backend
from engine import tool
from workflows import FLASHVSR_RUNTIME

assert not setup_backend.flashvsr_runtime_ready()
setup_backend.install_flashvsr_runtime(Event(), lambda _done, _total, message: print(message, flush=True))
assert setup_backend.flashvsr_runtime_ready()
assert not (internal.parent / "models" / "flashvsr-plus").exists()
environment = dict(os.environ, IMAGEIO_FFMPEG_EXE=tool("ffmpeg"))
with TemporaryDirectory(prefix="scalerina-turbo-rgb-") as folder:
    output = Path(folder) / "rgb-test.mp4"
    subprocess.run([str(FLASHVSR_RUNTIME / "runtime" / "python.exe"), "-E", "-s", "-X", "utf8", "-c", """
import sys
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
writer = IncrementalVideoWriter(sys.argv[1], 24)
try:
    pixels = torch.zeros((1, 3, 2, 128, 128))
    pixels[:, 0] = 1.0
    pixels[:, 2] = -1.0
    writer.append(pixels)
finally:
    writer.close()
result = writer.verify()
assert result["frames"] == 2 and result["first_frame_color_mae"] <= 1, result
print("On-demand Turbo runtime and lossless RGB writer verified.")
""", str(output)], cwd=FLASHVSR_RUNTIME, env=environment, check=True)
