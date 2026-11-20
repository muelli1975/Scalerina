# Scalerina

[Deutsch](README_DE.md) · [Development status](docs/development.md)

Scalerina is a portable Windows desktop app for local AI video upscaling. It exports progressive SDR footage as H.264 MP4 and provides target size, aspect ratio, crop preview and test segment controls.

## Development status

All twelve upscalers are available on CPU and NVIDIA. On NVIDIA, Scalerina uses TensorRT with NVEncC.

CPU export uses ONNX Runtime. See the [development notes](docs/development.md) for the current validation scope.

## How it works

Video and audio are processed locally. The app sets up the TensorRT runtime on the first NVIDIA export. GitHub Actions verifies CPU export with a generated test video.

## Model and runtime licenses

The [third-party notices](licenses/) document the origins and terms that apply to the models, runtime and borrowed components.
