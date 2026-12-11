# Scalerina 1.1

[Deutsch](README_DE.md)

## Getting started

Extract the entire archive into a writable folder.

| System | Launch | Processing |
|---|---|---|
| Windows x64 | `Scalerina.exe` | NVIDIA, DirectML, CPU |
| Ubuntu 24.04 x64 | `./Start.sh` | CPU, CUDA |
| macOS 15 or later, Apple Silicon | Open `Scalerina.app` in the extracted folder | CPU, CoreML |

The macOS app is ad hoc signed. Python, FFmpeg, FFprobe and the model weights are included. FFmpeg and FFprobe are in `tools`, and the bundled ONNX models are in `models/onnx`. CPU export works offline and encodes H.264 with x264.

DirectML (Windows), CoreML (Apple Silicon) and CUDA (Linux with an NVIDIA GPU) use the same files in `models/onnx` and encode with x264. DirectML and Linux CUDA download their ONNX Runtime on first use. Linux CUDA requires compatible CUDA 12 and cuDNN 9 libraries. An unsupported model or unavailable provider produces an error. Choose CPU to process it with the CPU backend.

## Download models

Choose the device and open **Download models …** to the right of the device selector. You can do this without a source video. Models appear in the same groups and order as in the Method menu, including the bundled ONNX models. License notes appear beside each model. Scalerina checks existing model weights in the background and selects verified models. You can change the selection while verification is running.

The footer shows the remaining download size and runtime status. Shared downloads count once. **Download** starts the selection immediately. If additional files or a larger transfer are required, a **Download** button appears in the progress window.

Use **Hide** and **Model downloads …** to hide and reopen the progress window. You can export with ready methods while other weights download. Runtime setup waits for a running export to finish. Cancelling preserves resumable partial downloads.

## Upscaling a video

Choose a video file, an output folder, an upscaler and a target size. Scalerina exports progressive SDR footage as H.264 MP4. **4× Nomos8k SPAN OTF Strong**, **1080p** and **Entire video** are selected on first launch. To export a short test clip, clear **Entire video** and set its start time and length. The status bar shows the processing speed in frames per second.

Choose **Lanczos** for traditional scaling to the selected output size. This method requires no model download.

Under **Restoration at original size**, choose **1× Remaster DRUNet** for compression artifacts or **1× RGB max Denoise** for noisy cartoons. Choose **1×** as the target size to keep the original resolution. If you crop the video, the output keeps the crop dimensions.

Use **Choose crop …** to remove unwanted borders. With **Automatic (source)** you can move each edge independently. With a fixed aspect ratio and **Crop**, the selection keeps the chosen proportions. The video information also shows the cropped dimensions. Opening a new source resets the aspect ratio and crop.

**Second AI pass** is available when the target height exceeds the model’s native output height. With a 240-pixel input, 2× LiveActionV1 SPAN produces 480 pixels on its first pass. For a 720-pixel target, you can select a second pass.

## Pause and resume

Select **Pause** during an export. Select **Resume** to continue at the same point in the same Scalerina session. Video memory stays allocated during the pause.

If you close Scalerina while paused, you can save the export. Select **Resume** after reopening Scalerina to reuse that export's settings and skip completed videos. Keep the source and output folder available. **Cancel** clears the saved export and its temporary files. Completed MP4 files are kept.

For TensorRT, NVEncC runs continuously for each video and writes a temporary MP4 in the output folder. After restarting, Scalerina resumes after the last complete MP4 fragment. Saving and closing stops NVIDIA processing immediately. Scalerina recomputes an unfinished fragment when you resume. ONNX, FastVR, ReCaVSR and FlashVSR finalize the processed frames of the active section. Lanczos finishes its current section. Choose **Close now** to interrupt saving and keep the last complete checkpoint. After restarting, AI methods reload the model and video models read earlier frames for temporal context. Scalerina removes the saved export and its temporary files on completion.

Generative methods reload the model per section and use up to 16 preceding frames for context. Each output frame is included once. Section boundaries may affect the result compared with a single continuous model run.

## Processing a folder

Select **Folder …** to process the videos directly inside a folder in sequence. Subfolders are skipped. If the output folder is blank, the MP4 files go into the `output` subfolder. The export settings apply to the entire batch. Scalerina processes each full video and shows active, completed, and failed exports. Invalid input videos are skipped.

Use **After export** to close Scalerina or shut down the computer. You can change the choice while an export is running. The latest choice takes effect after the entire job succeeds. You can cancel shutdown during its 30-second countdown.

When Scalerina detects a variable input frame rate, it displays that the output will use a constant frame rate.

## NVIDIA on Windows

On Windows, NVIDIA is selected on first launch. For the first NVIDIA export using an ONNX model, Scalerina downloads NVEncC and the ONNX/TensorRT runtime to the `downloads` folder. Once it has verified the archives and installed the runtime in `backend`, it removes the archives. A remaining `.download` file lets the app resume an interrupted download. You can delete an empty `downloads` folder.

[Third-party sources and licenses](licenses/)

FastVR, FlashVSR+ Turbo and ReCaVSR INT8 share PyTorch with CUDA 13.2. Scalerina downloads the shared runtime once, then installs the additional packages for the selected model. You need an NVIDIA driver that supports CUDA 13.2.

## FlashVSR+ Turbo on Windows

**FlashVSR+ Turbo (CUDA)** is available in the Windows NVIDIA menu. On first use, Scalerina asks before downloading the CUDA runtime and about 7 GB of verified model weights. The weights go to `models/flashvsr-plus`. Start with a short excerpt and a small target size. FlashVSR+ Turbo requires a BF16-capable NVIDIA GPU and uses one AI pass. The initial run may take longer while Triton compiles its kernels.

## FastVR on Windows

**FastVR (CUDA)** restores video using temporal context.

If the runtime or model weights are missing, Scalerina asks for confirmation before downloading. The status bar shows the current file or setup step. FastVR needs about 10.5 GB of weights in addition to the runtime. FastVR automatically enables its official low-memory mode below 24 GB of VRAM. FastVR sends the processed frames directly to Scalerina's H.264 encoder. The resulting MP4 uses Scalerina's usual audio export path.

## ReCaVSR INT8 on Windows

**ReCaVSR INT8 (CUDA)** is available under “Generative video restoration”. It requires an NVIDIA RTX 30-series GPU or newer and a driver compatible with CUDA 13.2. Scalerina checks the CUDA and Triton kernels before downloading about 6.5 GB of weights. Additional kernels can take time to compile on the first export.

ReCaVSR processes the video in blocks at the selected output size and uses the FlashDecoder. When Scalerina detects a hard cut, it starts the model and decoder with a fresh history for the new shot. It is best suited to fairly clean footage. Heavy noise and visible compression blocks can produce patterns.

[ReCaVSR source and weights](https://github.com/kopperx/ReCaVSR) · [INT8 runtime and license notices](https://github.com/AmesianX/comfyui-recavsr)

