"""Install the pinned SeedVR2 runtime without downloading the model weights.

Exercise its actual CLI parser and Scalerina's RGB adapter using small CPU
tensors, not GPU inference. This is not a SeedVR2 quality/VRAM benchmark.
"""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

internal = Path(sys.argv[1])
sys.path.insert(0, str(internal))
import setup_backend
import seedvr2_setup
from video_diffusion_config import SEEDVR2, SEEDVR2_Q4, video_model_paths, video_worker_command
from cuda_runtime import model_python, shared_python

runtime, source, weights = video_model_paths(internal.parent, SEEDVR2)
assert video_model_paths(internal.parent, SEEDVR2_Q4) == (runtime, source, weights)
assert not runtime.exists()
assert setup_backend.shared_runtime_ready()
runtime.mkdir(parents=True)
update = lambda _done, _total, message: print(message, flush=True)
environment = runtime / "python"
setup_backend.install_model_packages(environment, seedvr2_setup.PACKAGES, "SeedVR2 3B Q8", Event(), update)
setup_backend.install_seedvr2_sources(source, Event(), update)
setup_backend.capture(video_worker_command(internal.parent, internal, SEEDVR2, "check-import"), Event())
assert not weights.exists()
with TemporaryDirectory(prefix="scalerina-seedvr2-rgb-") as folder:
    subprocess.run([str(model_python(environment)), "-I", "-B", "-X", "utf8", "-c", """
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import torch
import seedvr2_inference as adapter
import seedvr2_setup as config
from video_diffusion_worker import StreamingVideoWriter
assert Path(torch.__file__).is_relative_to(Path(sys.argv[3]))
cli = adapter.check_runtime(require_cuda=False)
root = Path(sys.argv[4])
target = root / "encoded.mp4"
source = root / "input.mp4"
tiny = root / "mock.gguf"
tiny.write_bytes(b"test")
output = StreamingVideoWriter(target, 25, None, ffmpeg=sys.argv[5], fps="25/1",
                              width=64, height=48, quality="18", skip_context=1)

def fake_process(input_path, args, device_list, output_path, runner_cache):
    assert args.dit_model in (config.DIT, config.DIT_Q4) and args.batch_size == 5
    assert args.temporal_overlap == 2 and args.chunk_size == 9
    assert args.resolution == 48 and args.max_resolution == 64
    assert args.cache_dit and args.cache_vae and args.uniform_batch_size
    assert device_list == ["0"]
    seen.append((args.dit_model, runner_cache))
    frames = torch.zeros((3, 48, 64, 3))
    frames[0, :, :, 1] = 1.0  # warmup frame: must not be encoded
    frames[1, :, :, 0] = 1.0
    frames[2, :, :, 2] = 1.0
    writer = cli.save_frames_to_video(frames[:2], output_path)
    writer = cli.save_frames_to_video(frames[2:], output_path, writer=writer)
    writer.release()
    return 3

seen = []
cache = {}
with (patch.object(config, "weights_for", return_value=((tiny.name, "", 4, ""),)),
      patch.object(adapter, "check_runtime", return_value=cli),
      patch.object(cli, "process_single_file", side_effect=fake_process)):
    adapter.render(root, source, output, runner_cache=cache)
    second = StreamingVideoWriter(root / "encoded-q4.mp4", 25, None, ffmpeg=sys.argv[5], fps="25/1",
                                  width=64, height=48, quality="18", skip_context=1)
    adapter.render(root, source, second, runner_cache={}, dit=config.DIT_Q4)
assert [name for name, _ in seen] == [config.DIT, config.DIT_Q4]
assert seen[0][1] is cache
assert second.frame_count == 3
assert output.frame_count == 3 and target.is_file()
import subprocess
raw = subprocess.check_output([sys.argv[5], "-v", "error", "-i", str(target),
                               "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
size = 64 * 48 * 3
assert len(raw) == 2 * size
for data, expected in ((raw[:size], (255, 0, 0)), (raw[size:], (0, 0, 255))):
    offset = (24 * 64 + 32) * 3
    rgb = tuple(data[offset:offset+3])
    assert max(abs(a-b) for a,b in zip(rgb, expected)) < 8, rgb
print("SeedVR2 CLI import, RGB output, context removal and encoder verified; GPU inference not tested.")
""", str(internal), str(source), str(shared_python(internal.parent).parent), folder,
        str(internal.parent / "tools" / "ffmpeg.exe")], check=True)
