# Scalerina 1.1 (Test)

[Deutsch](README_DE.md) · [Download stable Scalerina 1.0](https://github.com/muelli1975/Scalerina/releases/tag/v1.0) · [User guide](docs/portable/README_EN.md)

Scalerina upscales videos locally and exports progressive SDR footage as H.264 MP4. Process a file or a folder of videos and choose a model, target size and aspect ratio. Single videos also support crop previews and short test exports.

## Platforms and processing

| Platform | CPU | NVIDIA |
| --- | --- | --- |
| Windows x64 | Yes | TensorRT and CUDA |
| Ubuntu 24.04 x64 | Yes | — |
| macOS 15+ (Apple Silicon) | Yes | — |

**CPU** offers 18 bundled ONNX models, including two models for cleanup at the original resolution, plus Lanczos scaling. CPU export works offline and uses x264.

On **NVIDIA under Windows**, the same ONNX models run with TensorRT and encode through NVEncC. **FastVR, FlashVSR+ Turbo, ReCaVSR INT8 and SeedVR2 3B Q8_0 / Q4_K_M (experimental)** are additional CUDA-only video models. These CUDA models encode the final video with x264. Scalerina downloads their runtimes and weights on first use. These models require a driver compatible with CUDA 13.2. FlashVSR+ Turbo and SeedVR2 require BF16 support, and ReCaVSR INT8 requires an RTX 30-series GPU or newer.

Video and audio are processed locally.

[Development notes](docs/development.md) · [Third-party licenses](licenses/)
