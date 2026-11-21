# Scalerina · Portable Testversion 0.1

[English](README_EN.md)

## Starten

Entpacke das gesamte Archiv in einen beschreibbaren Ordner.

| System | Start | Verarbeitung |
|---|---|---|
| Windows x64 | `Scalerina.exe` | NVIDIA oder CPU |
| Ubuntu 24.04 x64 | `./Start.sh` | CPU |
| macOS ab 15, Apple Silicon | `Scalerina.app` im entpackten Ordner öffnen | CPU |

Die Mac-Testfassung ist ad hoc signiert. Python, FFmpeg, FFprobe und die Gewichte der Upscaler sind enthalten. Der CPU-Export funktioniert offline und kodiert H.264 mit x264.

## Video vergrößern

Wähle eine Videodatei, einen Ausgabeordner, ein Verfahren und die Zielgröße. Scalerina exportiert progressives SDR-Material als H.264-MP4. Beim ersten Start ist ein Testausschnitt von zehn Sekunden voreingestellt. Für den vollständigen Export wähle **Ganzes Video**. Die Statuszeile zeigt die Verarbeitungsgeschwindigkeit in Bildern pro Sekunde.

Unter **Ausschnitt wählen …** kannst du störende Ränder entfernen. Bei **Automatisch (Quelle)** lassen sich die Ränder unabhängig verschieben. Mit festem Seitenverhältnis und **Beschneiden** bleibt das gewählte Verhältnis erhalten. Die Video-Info zeigt auch die Maße des beschnittenen Bildes.

**Zweiter KI-Durchlauf** ist verfügbar, wenn die Zielhöhe über der nativen Ausgabe des Modells liegt. Bei 240 Pixeln Eingangshöhe liefert LiveAction 2× im ersten Durchlauf 480 Pixel. Für eine Zielhöhe von 720 Pixeln kannst du den zweiten Durchlauf wählen.

## Real_SAFMN++ und NERVE OTF GAN testen

Die Windows-Testfassung enthält **Real_SAFMN++ 4×**. Vergleiche es mit
**NERVE OTF GAN 4×** und **RealESR General WDN v3** am selben kurzen Ausschnitt
mit gleicher Zielgröße und Exportqualität. Verwende jeweils einen KI-Durchlauf. Achte im laufenden Video auf feine
Texturen, Gesichter und mögliches Flimmern. Die Statuszeile zeigt die
Verarbeitungsgeschwindigkeit beim Export.

## NVIDIA unter Windows

Unter Windows ist beim ersten Start NVIDIA vorausgewählt. Beim ersten GPU-Export lädt Scalerina NVEncC und die ONNX-/TensorRT-Laufzeit in den Ordner `downloads`. Nach erfolgreicher Prüfung und Einrichtung in `backend` löscht sie die Archive. Eine verbliebene Datei mit der Endung `.download` dient zum Fortsetzen eines unterbrochenen Downloads. Einen leeren `downloads`-Ordner kannst du löschen.

[Quellen und Lizenzhinweise](_internal/licenses/)
