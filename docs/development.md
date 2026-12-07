# Earlier development snapshot

These notes describe the early preview source on this branch. See the [Scalerina 1.0 development notes](https://github.com/muelli1975/Scalerina/blob/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316/docs/development.md) for the published packages.

## Source layout

- `src/` contains the desktop UI, processing and backend setup. A portable build stages this code in its `_internal/` folder.
- `licenses/` contains third-party model and runtime notices.
- `.github/workflows/` contains automated validation.

## CPU export

The CPU path uses FFmpeg for decoding and encoding and the ONNX Runtime CPU provider for the model. It shares the aspect and crop controls, output naming, audio muxing and export verification with the NVIDIA path. The initial CI workflow checks a synthetic moving clip with audio and the pinned PurePhoto SPAN 4× model.

## H.264 quality settings

| Quality | x264 medium CRF | NVEncC P5 QVBR |
| --- | ---: | ---: |
| Sehr hoch | 18 | 22 |
| Hoch | 20 | 24 |
| Ausgewogen | 22 | 26 |
| Kompakt | 26 | 30 |

The x264 values also identify the saved quality selections. HandBrake recommends RF 18–22 for SD, RF 20–24 for 1080p and RF 22–28 for 2160p. The Compact setting uses CRF 26 to reduce file size while retaining more detail than CRF 28. Saved Compact selections from earlier builds keep their label. Medium is x264's default encoder preset and the CPU preset used in the comparisons below. The encoder preset controls coding effort and can change file size at a given CRF. [HandBrake quality settings](https://handbrake.fr/docs/en/latest/workflow/adjust-quality.html) · [x264 preset help](https://github.com/mirror/x264/blob/master/x264.c#L565-L591)

Spare Cores measured 15.2 MB at x264 CRF 18 and 16.7 MB at NVENC P4 CQ 22, with similar SSIM. Interpolating the published log bitrate tables gives NVENC CQ estimates of 24.2 and 26.4 for x264 CRF 20 and 22 on animation. For CRF 26 the corresponding CQ estimates are 30.1 on live action and 30.7 on animation. QVBR 30 favors the higher-quality end of those estimates. The published measurements used other hardware and presets. Actual file sizes depend on the footage and encode settings. [Spare Cores measurements](https://docs.sparecores.com/images/benchmark-ffmpeg/design-history/#nvenc-cq-sweep) · [RTX 4080 bitrate tables](https://github.com/mcxiaoke/ffconv-app/blob/master/docs/ffmpeg/ENCODER-VMAF-BENCHMARK-ANALYSIS-20260923.md)

## Packaging

GitHub Actions builds the portable Windows archive from the application code, packaged Python/Tk, pinned FFmpeg, and a pinned revision of the private model-assets branch. The model assets include the 22 original VideoUpscale ONNX files and the two FP32 exports of Helaman’s NomosUni SPAN MultiJPG 4× checkpoint. The builder checks each file's size and SHA-256, then verifies single-pass and two-pass CPU exports for each of the twelve models in an extracted copy.
