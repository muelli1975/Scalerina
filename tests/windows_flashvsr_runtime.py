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
from cuda_runtime import model_python, shared_python
from engine import tool
from workflows import FLASHVSR_RUNTIME

assert not setup_backend.flashvsr_runtime_ready()
setup_backend.install_flashvsr_runtime(Event(), lambda _done, _total, message: print(message, flush=True))
assert setup_backend.flashvsr_runtime_ready()
assert setup_backend.shared_runtime_ready()
assert not (internal.parent / "models" / "flashvsr-plus").exists()
environment = dict(os.environ, IMAGEIO_FFMPEG_EXE=tool("ffmpeg"))
with TemporaryDirectory(prefix="scalerina-turbo-rgb-") as folder:
    # Run the actual ReCaVSR worker entry point in a model venv sharing Triton.
    # Substitute only its hardware check. Compile and load a real extension.
    compiler_test_env = dict(environment, TRITON_CACHE_DIR=str(Path(folder) / "empty cache"))
    for name in ("CC", "CUDA_HOME", "CUDA_PATH"):
        compiler_test_env.pop(name, None)
    worker = internal / "video_diffusion_worker.py"
    subprocess.run([str(model_python(FLASHVSR_RUNTIME / "runtime")), "-I", "-c", """
import os, runpy, sys
from pathlib import Path
from types import SimpleNamespace

def check_runtime(_source):
    from triton.runtime.build import _find_compiler, compile_module_from_src
    from triton.windows_utils import find_cuda
    package = Path(sys.base_prefix) / "Lib" / "site-packages" / "triton"
    assert Path(sys.prefix) != Path(sys.base_prefix)
    assert Path(_find_compiler("c")) == package / "runtime" / "tcc" / "tcc.exe"
    cuda_bin, includes, libraries = find_cuda()
    assert Path(cuda_bin) == package / "backends" / "nvidia" / "bin"
    module = compile_module_from_src('''
#include <Python.h>
#include <cuda.h>
static struct PyModuleDef mod = { PyModuleDef_HEAD_INIT, "scalerina_probe", NULL, -1, NULL };
PyMODINIT_FUNC PyInit_scalerina_probe(void) { return PyModule_Create(&mod); }
''', "scalerina_probe", include_dirs=includes, library_dirs=libraries, libraries=["cuda"])
    assert module.__name__ == "scalerina_probe"
    print("ReCaVSR worker compiled and loaded its C extension with portable TinyCC.")

sys.modules["recavsr_inference"] = SimpleNamespace(check_runtime=check_runtime)
sys.argv = [sys.argv[1], "check", "recavsr", sys.argv[2]]
runpy.run_path(sys.argv[0], run_name="__main__")
""", str(worker), folder], env=compiler_test_env, check=True)
    output = Path(folder) / "rgb-test.mp4"
    subprocess.run([str(model_python(FLASHVSR_RUNTIME / "runtime")), "-E", "-s", "-X", "utf8", "-c", """
import sys
from pathlib import Path
import torch
import triton
from flashvsr_attn import stream_block_sparse_attention
from inference.output import IncrementalVideoWriter
from inference.request import InferenceResult
from inference.presets import stream_config_for_mode

assert torch.__version__ == "2.14.1+cu132"
assert Path(torch.__file__).is_relative_to(Path(sys.argv[2]))
assert Path(triton.__file__).is_relative_to(Path(sys.argv[2]))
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
sys.path.append(sys.argv[3])
from flashvsr_inference import checkpoint_writer
from worker_session import SavedPrefix
import os
destination = Path(sys.argv[1]).with_name("saved.mp4")
marker = destination.with_suffix(".request")
marker.touch()
os.environ["SCALERINA_SAVE_REQUEST"] = str(marker)
writer = checkpoint_writer(IncrementalVideoWriter, destination)(sys.argv[1], 24)
try:
    writer.append(pixels)
except SavedPrefix as saved:
    assert saved.frames == 2
else:
    raise AssertionError("The decoded FlashVSR block was not saved")
finally:
    writer.close()
writer.destination = destination
assert writer.verify()["frames"] == 2
print("On-demand Turbo runtime, lossless RGB writer and saved prefix verified.")
""", str(output), str(shared_python(internal.parent).parent), str(internal)], cwd=FLASHVSR_RUNTIME, env=environment, check=True)
