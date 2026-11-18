# Scalerina

[Deutsch](README_DE.md) · [Development status](docs/development.md)

Scalerina is a portable Windows desktop app for local AI video upscaling. It exports progressive SDR footage as H.264 MP4 and provides target size, aspect ratio, crop preview and test segment controls.

## Development status

The current source comes from the VideoUpscale 0.1 test build. The existing NVIDIA path uses NVEncC and TensorRT. PurePhoto SPAN 4× is part of the original model set.

CPU export with ONNX Runtime and temporal upscaling with EDVR-M are under development. See the [development notes](docs/development.md) for the current validation scope.

## How it works

Input video and audio are processed on the computer running the app. The first NVIDIA export prepares the required runtime files. For development, GitHub Actions runs the Windows CPU export check against a generated video.

## Model and runtime licenses

The [third-party notices](licenses/) document the origins and terms that apply to the models, runtime and borrowed components.
