# Scalerina 1.0

[Deutsch](README_DE.md) · [Download Scalerina 1.0](https://github.com/muelli1975/Scalerina/releases/tag/v1.0) · [User guide](https://github.com/muelli1975/Scalerina/blob/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316/docs/portable/README_EN.md)

Scalerina upscales videos locally and exports progressive SDR footage as H.264 MP4. Process a file or a folder of videos and choose a model, target size and aspect ratio. Single videos also support crop previews and short test exports.

## Platforms and processing

| Platform | CPU | NVIDIA |
| --- | --- | --- |
| Windows x64 | Yes | TensorRT and CUDA |
| Ubuntu 24.04 x64 | Yes | — |
| macOS 15+ (Apple Silicon) | Yes | — |

**CPU** offers 18 bundled ONNX models, including two models for cleanup at the original resolution, plus Lanczos scaling. CPU export works offline and uses x264.

On **NVIDIA under Windows**, the same ONNX models run with TensorRT and encode through NVEncC. **FastVR, FlashVSR+ Turbo and ReCaVSR INT8** are additional CUDA-only video models. These CUDA models encode the final video with x264. Scalerina downloads their runtimes and weights on first use. These three models require a driver compatible with CUDA 13.2. FlashVSR+ Turbo requires BF16 support, and ReCaVSR INT8 requires an RTX 30-series GPU or newer.

Video and audio are processed locally.

[Source for the current 1.0 packages](https://github.com/muelli1975/Scalerina/tree/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316) · [Development notes](https://github.com/muelli1975/Scalerina/blob/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316/docs/development.md) · [Third-party licenses](https://github.com/muelli1975/Scalerina/tree/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316/licenses)
