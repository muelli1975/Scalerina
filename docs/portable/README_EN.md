# Scalerina · Portable preview 0.1

[Deutsch](README_DE.md)

## Getting started

Extract the entire archive into a writable folder.

| System | Launch | Processing |
|---|---|---|
| Windows x64 | `Scalerina.exe` | NVIDIA or CPU |
| Ubuntu 24.04 x64 | `./Start.sh` | CPU |
| macOS 15 or later, Apple Silicon | Open `Scalerina.app` in the extracted folder | CPU |

The Mac preview is ad hoc signed. Python, FFmpeg, FFprobe and the model weights are included. CPU export works offline and encodes H.264 with x264.

## Upscaling a video

Choose a video file, an output folder, an upscaler and a target size. Scalerina exports progressive SDR footage as H.264 MP4. On first launch, the test clip defaults to the first ten seconds. Choose **Entire video** for a full export. The status bar shows the processing speed in frames per second.

Use **Choose crop …** to remove unwanted borders. With **Automatic (source)** you can move each edge independently. With a fixed aspect ratio and **Crop**, the selection keeps the chosen proportions. The video information also shows the cropped dimensions.

**Second AI pass** is available when the target height exceeds the model’s native output height. With a 240-pixel input, LiveAction 2× produces 480 pixels on its first pass. For a 720-pixel target, you can select a second pass.

## Testing NERVE OTF GAN 4×

Compare **NERVE OTF GAN** and **Nomos8k SPAN OTF Strong** using the same short
clip, target size and export quality. Use one AI pass for each model. Watch
fine textures, faces and any flicker during playback. The status bar shows
the export processing speed.

## NVIDIA on Windows

On Windows, NVIDIA is selected on first launch. For the first GPU export, Scalerina downloads NVEncC and the ONNX/TensorRT runtime to the `downloads` folder. Once it has verified the archives and installed the runtime in `backend`, it removes the archives. A remaining `.download` file lets the app resume an interrupted download. You can delete an empty `downloads` folder.

[Third-party sources and licenses](_internal/licenses/)

## Testing FlashVSR+ Turbo

When **FlashVSR+ Turbo (CUDA)** is available in the NVIDIA list, select it and start an export. On first export Scalerina downloads about 7 GB of verified model weights to `models/flashvsr-plus`. Start with a short excerpt and a small target size. FlashVSR+ Turbo requires a BF16-capable NVIDIA GPU and uses one AI pass. The initial run may take longer while Triton compiles its kernels.
## Testing FastVR and SwiftVR

**FastVR (CUDA)** and **SwiftVR (CUDA)** are additional test methods in the NVIDIA menu on Windows. For a fair comparison, use the same short clip and output size as FlashVSR+ Turbo. An output height of 720 pixels is a reasonable starting point.

If the runtime or model weights are missing, Scalerina asks for confirmation before downloading. The status bar shows the current file or setup step. FastVR needs about 10.5 GB of weights and SwiftVR about 20 GB, in addition to the runtime. FastVR automatically enables its official low-memory mode below 24 GB of VRAM. SwiftVR uses four-frame chunks. Temporary RGB frames in the output folder are removed after export. The resulting MP4 uses Scalerina's usual audio export path.
