# Development

## Source layout

- `src/` contains the desktop UI, processing and backend setup. A portable build stages this code in its `_internal/` folder.
- `licenses/` contains third-party model and runtime notices.
- `.github/workflows/` contains automated validation.

## CPU export

The CPU path uses FFmpeg for decoding and encoding and the ONNX Runtime CPU provider for the model. It shares the aspect and crop controls, output naming, audio muxing and export verification with the NVIDIA path. The source-level Windows check uses a synthetic moving clip with audio. The release workflow also exercises every bundled CPU model after extraction, including a second pass where supported.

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

GitHub Actions builds Windows x64, Ubuntu 24.04 x64 and Apple Silicon macOS 15+ from the same commit. The Windows GUI uses PyInstaller in onedir, windowed mode. Linux and macOS bundle the pinned Python runtime and compile FFmpeg with x264 from pinned sources.

Every package contains both portable guides. The portable root holds `tools/`, `licenses/` and `models/onnx/`. The app verifies and uses the shipped ONNX files in place. Program code and internal runtimes are in `_internal/`. The build verifies the model sizes and SHA-256 hashes, checks native startup, and exercises fresh and saved settings. The extracted release smoke test checks mixed folder inputs, VFR audio alignment and completion handling. It intercepts the shutdown command. The extracted Windows package exercises Turbo download confirmation and a mocked inference export. CI installs the pinned CUDA runtime into that extracted test copy and verifies its lossless writer. Users install the runtime and weights on first use. The hosted jobs have no NVIDIA GPU.

Routine CI does not publish artifacts. The manual preview workflow builds requested platforms. The release workflow builds all three platforms before staging a new release draft on `main` or refreshing a public release from an explicitly marked release candidate. A refresh checks the expected existing checksum asset and unchanged main and candidate revisions, fast-forwards main without rewriting history, and replaces the verified public assets while preserving the original tag. The release notes record the exact package source revision. FFmpeg 9.1 is pinned on all platforms, including the Windows CPU test. Model assets remain pinned to their separate history.

## SeedVR2 3B Q8_0 / Q4_K_M preview

The optional standalone backend is pinned to numz/ComfyUI-SeedVR2_VideoUpscaler commit f7362118d67db1045f4374428a0f5c814c7d0b7a (last standalone implementation 2.5.24). The Q8_0 GGUF and shared FP16 VAE are checked against fixed SHA-256 digests on download. The existing app-local CUDA runtime is shared. The adapter sends RGB frames directly to the existing writer; no intermediate PNG sequence or extra lossy encode. Batch size 5, streaming chunks of 9, overlap 2, checkpoint sections 33 and context 4 are provisional. CPU ONNX and SeedVR2 now retain a model worker across checkpoint sections of one video. SeedVR2 uses the upstream runner cache (CPU offload remains enabled); the temporal context is reconstructed from preceding input frames at each checkpoint boundary. Other CUDA video models still reload per section. The cache is not serialized across application restarts. Q4_K_M and Q8_0 share the same runtime and VAE, while only the selected DiT is downloaded. Verify actual model output, color, temporal consistency, memory, throughput, pause/resume and first-use installation on NVIDIA before publishing a stable 1.1. CI tests imports, the CLI parser, RGB writer and context removal with simulated inference; these do not establish GPU model functionality.
