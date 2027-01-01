# Scalerina 1.1

[English](README.md) · [Scalerina 1.1 herunterladen](https://github.com/muelli1975/Scalerina/releases/tag/v1.1) · [Bedienungsanleitung](docs/portable/README_DE.md)

Scalerina vergrößert Videos lokal und exportiert progressives SDR-Material als H.264-MP4. Verarbeite eine Datei oder einen Videoordner und wähle Modell, Zielgröße und Seitenverhältnis. Für Einzelvideos stehen eine Beschnittvorschau und kurze Testexporte zur Verfügung.

## Plattformen und Verarbeitung

| Plattform | CPU | Zusätzliche Backends in 1.1 |
| --- | --- | --- |
| Windows x64 | Ja | TensorRT, CUDA |
| Ubuntu 24.04 x64 | Ja | — |
| macOS 15+ (Apple Silicon) | Ja | — |

Auf der **CPU** stehen 18 mitgelieferte ONNX-Modelle zur Verfügung, darunter zwei zur Bereinigung bei Originalgröße. Dazu kommt die Lanczos-Skalierung. Der CPU-Export funktioniert offline und verwendet x264.

Mit **NVIDIA unter Windows** laufen dieselben ONNX-Modelle mit TensorRT und kodieren über NVEncC. **FastVR, FlashVSR+ Turbo und ReCaVSR INT8** sind zusätzliche Videomodelle für CUDA. Diese CUDA-Modelle kodieren das fertige Video mit x264. Scalerina lädt ihre Laufzeiten und Gewichte beim ersten Einsatz. Die drei Modelle brauchen einen CUDA-13.2-fähigen Treiber. FlashVSR+ Turbo setzt BF16-Unterstützung voraus, ReCaVSR INT8 eine GPU ab der RTX-30-Serie.

Bild und Ton werden lokal verarbeitet.

[Entwicklungsnotizen](docs/development.md) · [Drittanbieterlizenzen](licenses/)

Für eigenen Code und Dokumentation gilt die [MIT-Lizenz](LICENSE). Modelle und Komponenten Dritter behalten ihre jeweiligen Lizenzen.
