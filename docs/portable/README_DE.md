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

## NERVE OTF GAN 4× testen

Wähle für einen Vergleich denselben kurzen Ausschnitt, dieselbe Zielgröße und
dieselbe Exportqualität für **NERVE OTF GAN** und **Nomos8k SPAN OTF Strong**.
Verwende für beide einen KI-Durchlauf. Achte im laufenden Video auf feine
Texturen, Gesichter und mögliches Flimmern. Die Statuszeile zeigt die
Verarbeitungsgeschwindigkeit beim Export.

## NVIDIA unter Windows

Unter Windows ist beim ersten Start NVIDIA vorausgewählt. Beim ersten GPU-Export lädt Scalerina NVEncC und die ONNX-/TensorRT-Laufzeit in den Ordner `downloads`. Nach erfolgreicher Prüfung und Einrichtung in `backend` löscht sie die Archive. Eine verbliebene Datei mit der Endung `.download` dient zum Fortsetzen eines unterbrochenen Downloads. Einen leeren `downloads`-Ordner kannst du löschen.

[Quellen und Lizenzhinweise](_internal/licenses/)

## FlashVSR+ Turbo testen

Wenn **FlashVSR+ Turbo (CUDA)** in der NVIDIA-Auswahl angeboten wird, wähle das Verfahren und starte den Export. Beim ersten Export lädt Scalerina rund 7 GB geprüfte Modellgewichte nach `models/flashvsr-plus`. Für den ersten Vergleich genügt ein kurzer Ausschnitt mit kleiner Zielauflösung. FlashVSR+ Turbo benötigt eine BF16-fähige NVIDIA-GPU und verwendet einen einzelnen KI-Durchlauf. Die erste Verarbeitung kann durch die Triton-Kompilierung länger dauern.
## FastVR und SwiftVR testen

**FastVR (CUDA)** und **SwiftVR (CUDA)** sind zusätzliche Testverfahren im NVIDIA-Menü unter Windows. Für einen fairen Vergleich denselben kurzen Ausschnitt und dieselbe Zielgröße wie bei FlashVSR+ Turbo verwenden. Für den ersten Lauf sind 720 Pixel Ausgabehöhe ein sinnvoller Ausgangspunkt.

Fehlen Laufzeit oder Modellgewichte, fragt Scalerina vor dem Download nach. Die Statusanzeige zeigt, welche Dateien gerade geladen werden und welchen Schritt der Einrichtung Scalerina ausführt. FastVR lädt rund 10,5 GB Gewichte, SwiftVR rund 20 GB, jeweils zusätzlich zur Laufzeit. FastVR schaltet den offiziellen Low-Memory-Modus bei weniger als 24 GB Grafikspeicher automatisch ein. SwiftVR verwendet Blöcke mit vier Frames. Die temporären RGB-Einzelbilder im Ausgabeordner werden nach dem Export entfernt. Die fertige MP4 enthält die Tonspur gemäß der üblichen Scalerina-Exportlogik.
