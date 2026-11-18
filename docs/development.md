# Development

## Source layout

- `src/` contains the desktop UI, processing and backend setup. A portable build stages this code in its `_internal/` folder.
- `licenses/` contains third-party model and runtime notices.
- `.github/workflows/` contains automated validation.

## CPU export

The CPU path uses FFmpeg for decoding and encoding and the ONNX Runtime CPU provider for the model. It shares the aspect and crop controls, output naming, audio muxing and export verification with the NVIDIA path. The initial CI workflow checks a synthetic moving clip with audio and the pinned PurePhoto SPAN 4× model.

## EDVR-M

The NVIDIA integration uses a five-frame ONNX input. Model input dimensions must match the prepared video. The EDVR-M Actions workflow builds 320 × 240 and 352 × 288 candidates from the official REDS weights using the HWEnc exporter. It compares each ONNX graph with the PyTorch reference and builds the manifest used by the application. Validate processing on NVIDIA hardware with TensorRT, including frame count and the first and last renders.

## Packaging

A portable archive needs the application source, packaged Python/Tk, native dependencies, and the registered model files. A source checkout and an Actions CPU test report serve development. A downloadable app build is tracked separately when those packaging inputs and the tests are ready.
