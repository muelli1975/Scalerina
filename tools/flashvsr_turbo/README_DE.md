# FlashVSR+ Turbo für Scalerina testen

Separates Windows-x64-Testpaket mit dem offiziellen Turbo-Preset, eigenem Python und CUDA-PyTorch. Der Scalerina-Testbuild mit den ONNX-Modellen dient zum direkten Vergleich. Das NVIDIA-GPU-Rendering steht nach der Paketprüfung in GitHub Actions noch aus.

## Erster kurzer Test

ZIP vollständig entpacken und PowerShell im Ordner `FlashVSR Plus Turbo` öffnen. Benötigt werden eine NVIDIA-GPU mit BF16-Unterstützung, ein aktueller NVIDIA-Treiber und ungefähr 7,02 GB freier Platz für die Modellgewichte zusätzlich zum entpackten Paket. Der Download schreibt die Gewichte in `ckpts` im Testordner.

```powershell
.\runtime\python.exe -I .\download_weights.py
Measure-Command { .\runtime\python.exe -E -s -X utf8 -u -m inference.run_stream --mode turbo --attn-kernel triton_block_sparse --input testclip.mp4 --output turbo-test.mp4 --width 768 --height 512 --decode-every 4 --serial-tiny-decoder | Out-Host } | Select-Object TotalSeconds
```

`testclip.mp4` ist ein erzeugter Clip mit 48 Frames bei 24 fps und 192 × 128 Pixeln. Das Ergebnis `turbo-test.mp4` hat 768 × 512 Pixel. Der erste Durchlauf kann zusätzlich Zeit für das Kompilieren der Triton-Kernel brauchen. Für einen zweiten Zeitwert den Befehl mit einem neuen Ausgabedateinamen wiederholen.

Für ein eigenes Video einen ausdrücklich gewählten Pfad bei `--input` angeben. Mit `--max-frames 48` lässt sich der Export auf den Anfang begrenzen. Zielbreite und Zielhöhe sind Vielfache von 128. Die offizielle CLI schneidet mittig auf das gewünschte Seitenverhältnis zu. Für einen nach Geschwindigkeit vergleichbaren Export in Scalerina denselben Ausschnitt und dieselbe Zielgröße verwenden.

Falls der Treiber oder die Triton-Kompilierung einen Fehler meldet, lässt sich das Turbo-Modell separat mit `--attn-kernel sdpa` starten. Das ist der langsamere PyTorch-Pfad. Die Befehle melden das gewählte Backend ausdrücklich.

Quellen: offizieller FlashVSR+-Code von OpenImagingLab (`b515ffc6dba57fdc9ad84c66cadd87d05f27590a`), Originalgewichte von ruchangyao (Revision und Prüfsummen in `weights.json`).
