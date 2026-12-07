# Scalerina 1.0

[English](README.md) · [Scalerina 1.0 herunterladen](https://github.com/muelli1975/Scalerina/releases/tag/v1.0) · [Bedienungsanleitung](https://github.com/muelli1975/Scalerina/blob/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316/docs/portable/README_DE.md)

Scalerina vergrößert Videos lokal und exportiert progressives SDR-Material als H.264-MP4. Verarbeite eine Datei oder einen Videoordner und wähle Modell, Zielgröße und Seitenverhältnis. Für Einzelvideos stehen eine Beschnittvorschau und kurze Testexporte zur Verfügung.

## Plattformen und Verarbeitung

| Plattform | CPU | NVIDIA |
| --- | --- | --- |
| Windows x64 | Ja | TensorRT und CUDA |
| Ubuntu 24.04 x64 | Ja | — |
| macOS 15+ (Apple Silicon) | Ja | — |

Auf der **CPU** stehen 18 mitgelieferte ONNX-Modelle zur Verfügung, darunter zwei zur Bereinigung bei Originalgröße. Dazu kommt die Lanczos-Skalierung. Der CPU-Export funktioniert offline und verwendet x264.

Mit **NVIDIA unter Windows** laufen dieselben ONNX-Modelle mit TensorRT und kodieren über NVEncC. **FastVR, FlashVSR+ Turbo und ReCaVSR INT8** sind zusätzliche Videomodelle für CUDA. Diese CUDA-Modelle kodieren das fertige Video mit x264. Scalerina lädt ihre Laufzeiten und Gewichte beim ersten Einsatz. Die drei Modelle brauchen einen CUDA-13.2-fähigen Treiber. FlashVSR+ Turbo setzt BF16-Unterstützung voraus, ReCaVSR INT8 eine GPU ab der RTX-30-Serie.

Bild und Ton werden lokal verarbeitet.

[Quellstand der aktuellen 1.0-Pakete](https://github.com/muelli1975/Scalerina/tree/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316) · [Entwicklungsnotizen](https://github.com/muelli1975/Scalerina/blob/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316/docs/development.md) · [Drittanbieterlizenzen](https://github.com/muelli1975/Scalerina/tree/f83da3954fd3570f6ec3e36d7fdb89a3d4a8b316/licenses)
