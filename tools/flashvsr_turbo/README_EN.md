# FlashVSR+ Turbo comparison for Scalerina

Separate Windows x64 comparison package with the official Turbo preset, a portable Python runtime and CUDA PyTorch. Use the Scalerina preview with the ONNX models as a baseline. GitHub Actions validates the package. NVIDIA GPU rendering remains to be tested.

## First short test

Extract the whole ZIP and open PowerShell in `FlashVSR Plus Turbo`. You need a BF16-capable NVIDIA GPU, a recent NVIDIA driver, and about 7.02 GB beyond the extracted package for the weights. The download writes to `ckpts` inside the package directory.

```powershell
.\runtime\python.exe -I .\download_weights.py
Measure-Command { .\runtime\python.exe -E -s -X utf8 -u -m inference.run_stream --mode turbo --attn-kernel triton_block_sparse --input testclip.mp4 --output turbo-test.mp4 --width 768 --height 512 --decode-every 4 --serial-tiny-decoder | Out-Host } | Select-Object TotalSeconds
```

The generated input has 48 frames at 24 fps and 192 × 128 pixels. The result `turbo-test.mp4` has 768 × 512 pixels. The first run can include Triton kernel compilation. Repeat with a new output filename for a second measurement.

To use your own footage, pass the intended path to `--input`. Use `--max-frames 48` to test only the start. Output width and height must be multiples of 128. The official CLI center-crops to the requested aspect ratio. For a speed comparison, export the same excerpt at the same output size in Scalerina.

If the driver or Triton compiler reports an error, `--attn-kernel sdpa` runs the Turbo model through the slower PyTorch backend. The command reports the selected backend.

Sources: official OpenImagingLab FlashVSR+ code (`b515ffc6dba57fdc9ad84c66cadd87d05f27590a`), original ruchangyao weights (revision and checksums in `weights.json`).
