"""Run optional video restorers in their portable Python environments."""
import json
import os
import sys


def main():
    command, method, repository, *args = sys.argv[1:]
    if method != "fastvr":
        raise ValueError(f"Unknown video model: {method}")
    sys.path.insert(0, repository)
    if command == "download":
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import tqdm

        repo, revision, weights, *files = args
        for filename in files:
            print("scalerina_weight=" + json.dumps(filename), flush=True)

            class DownloadProgress(tqdm):
                def display(self, msg=None, pos=None):
                    if self.unit == "B" and not self.desc.endswith(": downloading bytes"):
                        progress = (filename, int(self.n), int(self.total) if self.total else None)
                        print("scalerina_download=" + json.dumps(progress), flush=True)

            hf_hub_download(repo, filename, revision=revision, local_dir=weights,
                            token=False, tqdm_class=DownloadProgress)
        return

    if command == "check":
        from importlib import import_module

        import_module("fastvr.inference.runner")
        return

    weights, source, folder, input_height, width, height, ffmpeg = args
    os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg
    os.environ["FFMPEG_PATH"] = ffmpeg
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA-capable NVIDIA GPU with native BF16 support is required")
    from fastvr.infer import main as infer

    infer(["--ckpt_path", weights, "--input", source, "--output_dir", folder,
           "--upscale", str(int(height) / int(input_height)), "--streaming",
           "--low_memory", "auto", "--save_formats", "png", "--png_name_mode", "index"])


if __name__ == "__main__":
    main()
