# Scalerina

[English](README.md) · [Entwicklungsstand](docs/development.md)

Scalerina ist eine portable Windows-App zum lokalen Hochskalieren von Videos mit KI. Die App exportiert progressives SDR-Material als H.264-MP4. Zielgröße, Seitenverhältnis, Beschnitt mit Vorschau und kurzer Testausschnitt sind einstellbar.

## Entwicklungsstand

Der Quellstand basiert auf VideoUpscale 0.1. Der vorhandene NVIDIA-Pfad nutzt NVEncC und TensorRT. PurePhoto SPAN 4× gehört zur bestehenden Modellauswahl.

Der CPU-Export mit ONNX Runtime und das zeitliche Upscaling mit EDVR-M sind in Entwicklung. Die [Entwicklungsnotizen](docs/development.md) beschreiben den Prüfumfang.

## Verarbeitung

Bild und Ton werden lokal verarbeitet. Beim ersten NVIDIA-Export richtet die App die benötigten Laufzeitdateien ein. GitHub Actions prüft den CPU-Export unter Windows mit einem automatisch erzeugten Testclip.

## Modelle und Laufzeiten

Die [Drittanbieterhinweise](licenses/) dokumentieren Herkunft und Lizenzbedingungen der Modelle, Laufzeiten und übernommenen Komponenten.
