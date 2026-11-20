# Scalerina

[English](README.md) · [Entwicklungsstand](docs/development.md)

Scalerina ist eine portable Windows-App zum lokalen Hochskalieren von Videos mit KI. Die App exportiert progressives SDR-Material als H.264-MP4. Zielgröße, Seitenverhältnis, Beschnitt mit Vorschau und kurzer Testausschnitt sind einstellbar.

## Entwicklungsstand

Die Testversion bietet zwölf Upscaler auf CPU und NVIDIA an. Auf NVIDIA verwendet Scalerina TensorRT mit NVEncC.

Der CPU-Export nutzt ONNX Runtime. Die [Entwicklungsnotizen](docs/development.md) beschreiben den Prüfumfang.

## Verarbeitung

Bild und Ton werden lokal verarbeitet. Beim ersten NVIDIA-Export richtet die App die TensorRT-Laufzeit ein. GitHub Actions prüft den CPU-Export mit einem automatisch erzeugten Testvideo.

## Modelle und Laufzeiten

Die [Drittanbieterhinweise](licenses/) dokumentieren Herkunft und Lizenzbedingungen der Modelle, Laufzeiten und übernommenen Komponenten.
