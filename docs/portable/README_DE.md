# Scalerina 1.1 (Test)

[English](README_EN.md)

## Starten

Entpacke das gesamte Archiv in einen beschreibbaren Ordner.

| System | Start | Verarbeitung |
|---|---|---|
| Windows x64 | `Scalerina.exe` | NVIDIA oder CPU |
| Ubuntu 24.04 x64 | `./Start.sh` | CPU |
| macOS ab 15, Apple Silicon | `Scalerina.app` im entpackten Ordner öffnen | CPU |

Die macOS-App ist ad hoc signiert. Python, FFmpeg, FFprobe und die Gewichte der Upscaler sind enthalten. FFmpeg und FFprobe liegen in `tools`, die mitgelieferten ONNX-Modelle in `models/onnx`. Der CPU-Export funktioniert offline und kodiert H.264 mit x264.

## Video vergrößern

Wähle eine Videodatei, einen Ausgabeordner, ein Verfahren und die Zielgröße. Scalerina exportiert progressives SDR-Material als H.264-MP4. Beim ersten Start sind **4× Nomos8k SPAN OTF Strong**, **1080p** und **Ganzes Video** ausgewählt. Für einen kurzen Test deaktiviere **Ganzes Video** und gib Start und Länge ein. Die Statuszeile zeigt die Verarbeitungsgeschwindigkeit in Bildern pro Sekunde.

Wähle **Lanczos** für eine klassische Skalierung auf die gewählte Ausgabegröße. Das Verfahren benötigt keinen Modelldownload.

Unter **Bereinigung bei Originalgröße** findest du **1× Remaster DRUNet** für Kompressionsartefakte und **1× RGB max Denoise** für verrauschten Zeichentrick. Wähle als Zielgröße **1×**, um die Auflösung beizubehalten. Wenn du einen Ausschnitt gewählt hast, gilt dessen Größe.

Unter **Ausschnitt wählen …** kannst du störende Ränder entfernen. Bei **Automatisch (Quelle)** lassen sich die Ränder unabhängig verschieben. Mit festem Seitenverhältnis und **Beschneiden** bleibt das gewählte Verhältnis erhalten. Die Video-Info zeigt auch die Maße des beschnittenen Bildes. Beim Öffnen einer neuen Quelle setzt Scalerina Seitenverhältnis und Bildausschnitt zurück.

**Zweiter KI-Durchlauf** ist verfügbar, wenn die Zielhöhe über der nativen Ausgabe des Modells liegt. Bei 240 Pixeln Eingangshöhe liefert 2× LiveActionV1 SPAN im ersten Durchlauf 480 Pixel. Für eine Zielhöhe von 720 Pixeln kannst du den zweiten Durchlauf wählen.

## Pausieren und fortsetzen

Klicke während eines Exports auf **Pausieren**. **Fortsetzen** rechnet im selben Programmfenster an derselben Stelle weiter. Grafikspeicher bleibt während der Pause belegt.

Wenn du Scalerina während der Pause schließt, kannst du den Auftrag speichern. Nach dem nächsten Start öffnet **Fortsetzen** den Auftrag mit seinen bisherigen Einstellungen und überspringt fertige Videos. Quelle und Ausgabeordner müssen verfügbar sein. **Abbrechen** entfernt den Auftragsstand und seine Zwischendateien. Fertige MP4-Dateien bleiben erhalten.

Bei TensorRT läuft NVEncC pro Video durch und schreibt eine temporäre MP4 im Ausgabeordner. Nach dem Neustart setzt Scalerina hinter dem letzten vollständig geschriebenen MP4-Fragment fort. Andere Verfahren sichern jeweils bis zu 240 fertige Ausgabebilder als Abschnitt. Beim Abschluss entfernt Scalerina den Auftragsstand und die Zwischendateien.

CPU-ONNX und SeedVR2 behalten ihren Modellprozess während eines Exports über die Sicherungsabschnitte hinweg. Die übrigen generativen Verfahren laden das Modell je Abschnitt und verarbeiten bis zu 16 vorherige Bilder als Kontext. SeedVR2 sichert Abschnitte von bis zu 33 Bildern und verwendet bis zu vier vorherige Bilder als Kontext. Beim Programmneustart wird das Modell neu geladen und am letzten geprüften Abschnitt fortgesetzt; RAM und VRAM werden nicht auf die Festplatte gespeichert. Im fertigen Video erscheint jedes Ausgabebild einmal. Abschnittsgrenzen können das Ergebnis gegenüber einem einzigen durchgehenden Modelllauf verändern.

## Einen Ordner verarbeiten

Klicke auf **Ordner …**, um die Videos direkt in einem Ordner nacheinander zu verarbeiten. Unterordner bleiben außen vor. Ohne ausgewählten Ausgabeordner landen die MP4-Dateien im Unterordner `output`. Die Einstellungen gelten für den gesamten Stapel. Scalerina verarbeitet die Videos in voller Länge und zeigt laufende, fertige und fehlgeschlagene Exporte an. Einen ungültigen Eingabefilm überspringt die App.

Unter **Nach dem Export** kannst du **Scalerina beenden** oder **Computer herunterfahren** auswählen, auch während der Export läuft. Die zuletzt gewählte Aktion wird nach erfolgreichem Abschluss des gesamten Auftrags ausgeführt. Beim Herunterfahren kannst du einen 30-Sekunden-Countdown abbrechen.

Bei erkannter variabler Eingangsbildrate zeigt Scalerina die Umwandlung in eine konstante Ausgangsbildrate an.

## NVIDIA unter Windows

Unter Windows ist beim ersten Start NVIDIA vorausgewählt. Beim ersten NVIDIA-Export mit einem ONNX-Modell lädt Scalerina NVEncC und die ONNX-/TensorRT-Laufzeit in den Ordner `downloads`. Nach erfolgreicher Prüfung und Einrichtung in `backend` löscht sie die Archive. Eine verbliebene Datei mit der Endung `.download` dient zum Fortsetzen eines unterbrochenen Downloads. Einen leeren `downloads`-Ordner kannst du löschen.

[Quellen und Lizenzhinweise](licenses/)

FastVR, FlashVSR+ Turbo, ReCaVSR INT8 und SeedVR2 3B Q8 teilen sich PyTorch mit CUDA 13.2. Scalerina lädt diese Basis einmal und installiert anschließend die Zusatzpakete für das gewählte Modell. Du brauchst einen NVIDIA-Treiber, der CUDA 13.2 unterstützt.

## FlashVSR+ Turbo unter Windows

**FlashVSR+ Turbo (CUDA)** steht unter Windows im NVIDIA-Menü. Beim ersten Einsatz fragt Scalerina nach und lädt die CUDA-Laufzeit sowie rund 7 GB geprüfte Modellgewichte. Die Gewichte landen in `models/flashvsr-plus`. Für den ersten Vergleich genügt ein kurzer Ausschnitt mit kleiner Zielauflösung. FlashVSR+ Turbo benötigt eine BF16-fähige NVIDIA-GPU und verwendet einen einzelnen KI-Durchlauf. Die erste Verarbeitung kann durch die Triton-Kompilierung länger dauern.

## FastVR unter Windows

**FastVR (CUDA)** restauriert Videos mit zeitlichem Kontext.

Fehlen Laufzeit oder Modellgewichte, fragt Scalerina vor dem Download nach. Die Statusanzeige zeigt, welche Dateien gerade geladen werden und welchen Schritt der Einrichtung Scalerina ausführt. FastVR lädt rund 10,5 GB Gewichte zusätzlich zur Laufzeit. FastVR schaltet den offiziellen Low-Memory-Modus bei weniger als 24 GB Grafikspeicher automatisch ein. FastVR gibt die berechneten Bilder direkt an Scalerinas H.264-Encoder weiter. Die fertige MP4 enthält die Tonspur gemäß der üblichen Scalerina-Exportlogik.

## ReCaVSR INT8 unter Windows

**ReCaVSR INT8 (CUDA)** ist unter „Generative Videorestaurierung“ verfügbar. Es benötigt eine NVIDIA-GPU ab der RTX-30-Serie und einen CUDA-13.2-fähigen Treiber. Scalerina prüft die CUDA- und Triton-Kernels vor dem Download der rund 6,5 GB Modellgewichte. Beim ersten Lauf kann die Kompilierung zusätzlicher Kernels Zeit kosten.

Das Modell verarbeitet das Video mit dem FlashDecoder blockweise in der gewählten Zielgröße. Erkennt Scalerina einen harten Schnitt, starten Modell und Decoder für die neue Einstellung mit leerem Verlauf. Es eignet sich besonders für weitgehend sauberes Material. Bei starkem Rauschen und sichtbaren Kompressionsblöcken können Muster entstehen.

[ReCaVSR-Quellcode und Modellgewichte](https://github.com/kopperx/ReCaVSR) · [INT8-Laufzeit und Lizenzhinweise](https://github.com/AmesianX/comfyui-recavsr)


## SeedVR2 3B unter Windows (Test)

**SeedVR2 3B Q8_0** und **SeedVR2 3B Q4_K_M** sind experimentelle generative Videomodelle für eine BF16-fähige NVIDIA-GPU. Sie verwenden 8-Bit- oder 4-Bit-GGUF-Gewichte und den Standalone-Inferenzpfad ohne separate ComfyUI-Anwendung. Beim ersten Einsatz fragt Scalerina vor dem Download der Laufzeit und rund 4,2 GB (Q8_0) bzw. 2,5 GB (Q4_K_M) Modellgewichte einschließlich gemeinsamem VAE nach. Das Modell verarbeitet mehrere Bilder gemeinsam mit zeitlichem Kontext. Teste zunächst einen kurzen Ausschnitt und eine kleine Zielauflösung. Qualität, Laufzeit und Grafikspeicherbedarf müssen noch auf einer echten GPU geprüft werden.
