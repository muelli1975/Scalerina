# Development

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
| Kompakt | 28 | 32 |

The x264 values also identify the saved quality selections. HandBrake recommends RF 18–22 for SD and RF 20–24 for 1080p. [HandBrake quality settings](https://handbrake.fr/docs/en/latest/workflow/adjust-quality.html)

Spare Cores measured 15.2 MB at x264 CRF 18 and 16.7 MB at NVENC P4 CQ 22, with similar SSIM. The remaining starting values round NVENC CQ estimates of 24.2, 26.4 and 31.9. These come from interpolating the log bitrate tables for x264 CRF 20 and 22 on animation and CRF 28 on live action, then solving for CQ at the same bitrate. The published measurements used other hardware and presets. Actual file sizes depend on the footage and encode settings. [Spare Cores measurements](https://docs.sparecores.com/images/benchmark-ffmpeg/design-history/#nvenc-cq-sweep) · [RTX 4080 bitrate tables](https://github.com/mcxiaoke/ffconv-app/blob/master/docs/ffmpeg/ENCODER-VMAF-BENCHMARK-ANALYSIS-20260923.md)

## Packaging

A portable archive needs the application source, packaged Python/Tk, native dependencies, and the registered model files. A source checkout and an Actions CPU test report serve development. A downloadable app build is tracked separately when those packaging inputs and the tests are ready.
