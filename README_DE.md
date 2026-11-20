# Scalerina

[English](README.md) · [Entwicklungsstand](docs/development.md)

Scalerina ist eine portable Windows-App zum lokalen Hochskalieren von Videos mit KI. Die App exportiert progressives SDR-Material als H.264-MP4. Zielgröße, Seitenverhältnis, Beschnitt mit Vorschau und kurzer Testausschnitt sind einstellbar.

## Entwicklungsstand

Die Testversion enthält elf Einzelbild-Upscaler und RealBasicVSR 4×. RealBasicVSR bereinigt die Bilder und wertet benachbarte Frames in überlappenden Bildfolgen aus. Das Modell berechnet eine native 4×-Ausgabe mit ONNX Runtime auf der CPU oder DirectML auf NVIDIA. Die übrigen NVIDIA-Verfahren nutzen NVEncC und TensorRT.

Der CPU-Export nutzt ONNX Runtime. Die [Entwicklungsnotizen](docs/development.md) beschreiben den Prüfumfang.

## Verarbeitung

Bild und Ton werden lokal verarbeitet. Gewichte und Laufzeit für RealBasicVSR sind in der portablen ZIP enthalten. Für die NVIDIA-Einzelbildmodelle richtet die App TensorRT beim ersten Einsatz ein. GitHub Actions prüft den CPU-Export unter Windows mit einem automatisch erzeugten Testclip.

## Modelle und Laufzeiten

Die [Drittanbieterhinweise](licenses/) dokumentieren Herkunft und Lizenzbedingungen der Modelle, Laufzeiten und übernommenen Komponenten.
