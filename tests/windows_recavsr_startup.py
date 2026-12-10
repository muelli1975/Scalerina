"""Exercise the first render request in the extracted ReCaVSR model environment."""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

internal = Path(sys.argv[1]).resolve()
sys.path.append(str(internal))


def serve(source):
    import recavsr_inference
    import video_diffusion_worker

    class ReadyForInference(Exception):
        pass

    def cpu_model(root, _weights):
        assert root == source
        from comfy.cli_args import args
        args.cpu = True
        return SimpleNamespace(cuda_device_context=lambda _device: nullcontext()), "cpu", None

    def verify_session(_memory, _model, height, width, _device):
        from recavsr import session
        assert Path(session.__file__).resolve() == source / "engine" / "recavsr" / "session.py"
        assert (height, width) == (736, 928)
        assert sum(valid for _, valid, _ in session.block_schedule(240)) == 240
        raise ReadyForInference

    sys.argv = [str(internal / "video_diffusion_worker.py"), "serve", "recavsr", str(source), "unused-weights"]
    with (patch.object(recavsr_inference, "load_model", cpu_model),
          patch.object(recavsr_inference, "configure_memory", verify_session)):
        try:
            video_diffusion_worker.main()
        except ReadyForInference:
            print("Cold ReCaVSR export worker loaded the pinned session for a 900 x 720 target.")
        else:
            raise AssertionError("The first request did not reach inference setup")


def main():
    import recavsr_setup
    import setup_backend
    from cuda_runtime import model_python
    from engine import tool
    from video_diffusion_config import RECAVSR, video_model_paths

    runtime, source, _ = video_model_paths(internal.parent, RECAVSR)
    runtime.mkdir(parents=True, exist_ok=True)
    environment = runtime / "python"
    cancel = Event()
    def update(_done, _total, message):
        print(message, flush=True)

    setup_backend.install_model_packages(environment, recavsr_setup.PACKAGES, "ReCaVSR", cancel, update)
    setup_backend.install_recavsr_sources(source, cancel, update)
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        clip = folder / "input.mp4"
        ffmpeg = tool("ffmpeg")
        subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=300x240:r=25",
                        "-frames:v", "1", str(clip)], check=True)
        cuts = folder / "cuts.json"
        cuts.write_text("[]", encoding="utf-8")
        request = [str(clip), str(folder / "output"), "300", "240", "900", "720", ffmpeg,
                   "25/1", "18", "0", "1", str(cuts)]
        subprocess.run([str(model_python(environment)), "-I", __file__, str(internal), str(source)],
                       input=(json.dumps(request) + "\n").encode(), check=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        serve(Path(sys.argv[2]))
    else:
        main()
