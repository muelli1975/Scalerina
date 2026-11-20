# Scalerina

[Deutsch](README_DE.md) · [Development status](docs/development.md)

Scalerina is a portable Windows desktop app for local AI video upscaling. It exports progressive SDR footage as H.264 MP4 and provides target size, aspect ratio, crop preview and test segment controls.

## Development status

The preview includes eleven single-frame upscalers and RealBasicVSR 4×. RealBasicVSR cleans frames and aligns neighboring frames in overlapping sequences before reconstructing the native 4× image. It uses ONNX Runtime on CPU or DirectML on NVIDIA. The other NVIDIA upscalers use NVEncC and TensorRT.

CPU export uses ONNX Runtime. See the [development notes](docs/development.md) for the current validation scope.

## How it works

Input video and audio are processed on the computer running the app. RealBasicVSR includes its model files and runtime in the portable ZIP. The single-frame NVIDIA models prepare their TensorRT runtime on first use. For development, GitHub Actions runs the Windows CPU export check against a generated video.

## Model and runtime licenses

The [third-party notices](licenses/) document the origins and terms that apply to the models, runtime and borrowed components.
