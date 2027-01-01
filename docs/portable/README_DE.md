# Scalerina 1.2

[English](README_EN.md)

Einzelne Videos oder einen Ordner mit Videos lokal skalieren und als progressive SDR-Videos ausgeben.

## Voraussetzungen und Start

Das gesamte Archiv in einen beschreibbaren Ordner entpacken.

| System | Start | Verarbeitung |
|---|---|---|
| Windows x64 | `Scalerina.exe` | NVIDIA, CPU |
| Ubuntu 24.04 x64 | `./Start.sh` | CPU |
| macOS ab 15, Apple Silicon | `Scalerina.app` im entpackten Ordner öffnen | CPU |

Die macOS-App ist ad hoc signiert. Python, FFmpeg, FFprobe und die Gewichte der Upscaler sind enthalten. FFmpeg und FFprobe liegen in `tools`, die mitgelieferten ONNX-Modelle in `models/onnx`. Der CPU-Export funktioniert offline und kodiert H.264 mit x264.

Im Verfahrensmenü steht Lanczos zuerst. Es folgen die Bereinigung bei Originalgröße und die Einzelbild-Upscaler nach Architektur. Verfügbare generative Videoverfahren stehen am Ende. Die Modellhinweise beschreiben geeignete Vorlagen und typische Bildeffekte.

## Erste Schritte

Eine Videodatei, einen Ausgabeordner, ein Verfahren und die Zielgröße wählen. Scalerina exportiert progressives SDR-Material als H.264-MP4. Beim ersten Start sind **4× Nomos8k SPAN OTF Strong**, **1080p** und **Ganzes Video** ausgewählt. Für einen kurzen Test **Ganzes Video** deaktivieren und Start und Länge eingeben. Die Statuszeile zeigt die Verarbeitungsgeschwindigkeit in Bildern pro Sekunde.

Für eine klassische Skalierung auf die gewählte Ausgabegröße **Lanczos** wählen. Das Verfahren benötigt keinen Modelldownload.

Unter **Bereinigung bei Originalgröße** stehen **1× Remaster DRUNet** für Kompressionsartefakte und **1× RGB max Denoise** für verrauschten Zeichentrick zur Verfügung. Zum Beibehalten der Auflösung als Zielgröße **1×** wählen. Bei einem Ausschnitt gilt dessen Größe.

Unter **Ausschnitt wählen …** lassen sich störende Ränder entfernen. Bei **Automatisch (Quelle)** lassen sich die Ränder unabhängig verschieben. Mit festem Seitenverhältnis und **Beschneiden** bleibt das gewählte Verhältnis erhalten. Die Video-Info zeigt auch die Maße des beschnittenen Bildes. Beim Öffnen einer neuen Quelle setzt Scalerina Seitenverhältnis und Bildausschnitt zurück.

KI-Upscaler verarbeiten jedes Bild einmal. Weicht die gewählte Zielgröße von der nativen Ausgabe des Modells ab, skaliert Scalerina anschließend auf die Zielgröße.

## Bedienung

### Pausieren und fortsetzen

Während eines Exports auf **Pausieren** klicken. **Fortsetzen** rechnet im selben Programmfenster an derselben Stelle weiter. Grafikspeicher bleibt während der Pause belegt.

Beim Schließen während einer Pause lässt sich der Auftrag speichern. Nach dem nächsten Start öffnet **Fortsetzen** den Auftrag mit seinen bisherigen Einstellungen und überspringt fertige Videos. Quelle und Ausgabeordner müssen verfügbar sein. **Abbrechen** entfernt den Auftragsstand und seine Zwischendateien. Fertige MP4-Dateien bleiben erhalten.

Bei TensorRT läuft NVEncC pro Video durch und schreibt eine temporäre MP4 im Ausgabeordner. Nach dem Neustart setzt Scalerina hinter dem letzten vollständig geschriebenen MP4-Fragment fort. Beim Speichern und Schließen beendet Scalerina den laufenden NVEncC-Prozess. Ein noch offenes Fragment wird beim Fortsetzen neu berechnet. ONNX, FastVR, ReCaVSR und FlashVSR schließen die bereits berechneten Bilder des laufenden Abschnitts ab. Lanczos beendet den laufenden Abschnitt. Mit **Jetzt beenden** lässt sich das Sichern unterbrechen. Der letzte vollständige Sicherungsstand bleibt erhalten. Nach dem Neustart laden KI-Verfahren ihr Modell neu. Videomodelle lesen einige vorherige Bilder als Kontext erneut ein. Beim Abschluss entfernt Scalerina den Auftragsstand und die Zwischendateien.

Die generativen Verfahren behalten das Modell zwischen den Abschnitten im Speicher. Für den zeitlichen Anschluss können sie bis zu 16 vorherige Bilder erneut verarbeiten. Im fertigen Video erscheint jedes Ausgabebild einmal. Abschnittsgrenzen können das Ergebnis gegenüber einem einzigen durchgehenden Modelllauf verändern.

### Einen Ordner verarbeiten

Auf **Ordner …** klicken, um die Videos direkt in einem Ordner nacheinander zu verarbeiten. Unterordner bleiben außen vor. Ohne ausgewählten Ausgabeordner landen die MP4-Dateien im Unterordner `output`. Die Einstellungen gelten für den gesamten Stapel. Scalerina verarbeitet die Videos in voller Länge und zeigt laufende, fertige und fehlgeschlagene Exporte an. Einen ungültigen Eingabefilm überspringt die App.

Unter **Nach dem Export** lassen sich **Scalerina beenden** oder **Computer herunterfahren** auswählen, auch während der Export läuft. Die zuletzt gewählte Aktion wird nach erfolgreichem Abschluss des gesamten Auftrags ausgeführt. Das Herunterfahren lässt sich während des 30-Sekunden-Countdowns abbrechen.

Bei erkannter variabler Eingangsbildrate zeigt Scalerina die Umwandlung in eine konstante Ausgangsbildrate an.

## Eingabe und Ausgabe

Die Ausgabe ist H.264 in MP4. Bei einer Bildfolge die Bildrate und die lückenlose Nummerierung prüfen.

## Modelle und Downloads

### Modelle vorab laden

Das Gerät wählen und rechts daneben **Modelle vorab laden …** öffnen. Ein Quellvideo ist dafür nicht nötig. Die Modelle stehen in denselben Gruppen und in derselben Reihenfolge wie im Verfahrensmenü. Auch die mitgelieferten ONNX-Modelle sind aufgeführt. Die Lizenzhinweise stehen neben den Modellen. Scalerina hakt Modelle an, wenn alle zugehörigen Dateien mit der erwarteten Größe vorliegen. Die Inhaltsprüfung erfolgt beim Herunterladen oder vor der Verwendung. Die Auswahl lässt sich bereits während der Größenprüfung ändern.

Unter der Auswahl stehen die verbleibende Downloadmenge und der Zustand der Laufzeiten. Gemeinsame Downloads werden einmal gezählt. **Vorab laden** startet die Auswahl direkt. Nur wenn weitere Dateien oder eine größere Downloadmenge hinzukommen, erscheint **Herunterladen** im Fortschrittsfenster.

Über **Ausblenden** und **Modelldownloads …** lässt sich das Fortschrittsfenster schließen und wieder anzeigen. Während des Ladens sind Exporte mit einsatzbereiten Verfahren möglich. Die Einrichtung wartet auf das Ende eines laufenden Exports. Ein Abbruch erhält fortsetzbare Teildateien.

### NVIDIA unter Windows

Erkennt Scalerina unter Windows eine NVIDIA-GPU, ist NVIDIA beim ersten Start vorausgewählt. Beim ersten NVIDIA-Export mit einem ONNX-Modell lädt Scalerina NVEncC und die ONNX-/TensorRT-Laufzeit in den Ordner `downloads`. Nach erfolgreicher Prüfung und Einrichtung in `backend` löscht sie die Archive. Eine verbliebene Datei mit der Endung `.download` dient zum Fortsetzen eines unterbrochenen Downloads. Ein leerer `downloads`-Ordner kann gelöscht werden.

[Quellen und Lizenzhinweise](licenses/)

FastVR, FlashVSR+ Turbo und ReCaVSR INT8 teilen sich PyTorch mit CUDA 13.2. Scalerina lädt diese Basis einmal und installiert anschließend die Zusatzpakete für das gewählte Modell. Erforderlich ist ein NVIDIA-Treiber, der CUDA 13.2 unterstützt.

### FlashVSR+ Turbo unter Windows

**FlashVSR+ Turbo (CUDA)** steht unter Windows im NVIDIA-Menü. Beim ersten Einsatz fragt Scalerina nach und lädt die CUDA-Laufzeit sowie rund 7 GB geprüfte Modellgewichte. Die Gewichte landen in `models/flashvsr-plus`. Für den ersten Vergleich genügt ein kurzer Ausschnitt mit kleiner Zielauflösung. FlashVSR+ Turbo benötigt eine BF16-fähige NVIDIA-GPU und verwendet einen einzelnen KI-Durchlauf. Die erste Verarbeitung kann durch die Triton-Kompilierung länger dauern.

### FastVR unter Windows

**FastVR (CUDA)** restauriert Videos mit zeitlichem Kontext.

Fehlen Laufzeit oder Modellgewichte, fragt Scalerina vor dem Download nach. Die Statusanzeige zeigt, welche Dateien gerade geladen werden und welchen Schritt der Einrichtung Scalerina ausführt. FastVR lädt rund 10,5 GB Gewichte zusätzlich zur Laufzeit. FastVR schaltet den offiziellen Low-Memory-Modus bei weniger als 24 GB Grafikspeicher automatisch ein. FastVR gibt die berechneten Bilder direkt an Scalerinas H.264-Encoder weiter. Die fertige MP4 enthält die Tonspur gemäß der üblichen Scalerina-Exportlogik.

### ReCaVSR INT8 unter Windows

**ReCaVSR INT8 (CUDA)** ist unter „Generative Videorestaurierung“ verfügbar. Es benötigt eine NVIDIA-GPU ab der RTX-30-Serie und einen CUDA-13.2-fähigen Treiber. Scalerina prüft die CUDA- und Triton-Kernels vor dem Download der rund 6,5 GB Modellgewichte. Beim ersten Lauf kann die Kompilierung zusätzlicher Kernels Zeit kosten.

Das Modell verarbeitet das Video mit dem FlashDecoder blockweise in der gewählten Zielgröße. Erkennt Scalerina einen harten Schnitt, starten Modell und Decoder für die neue Einstellung mit leerem Verlauf. Es eignet sich besonders für weitgehend sauberes Material. Bei starkem Rauschen und sichtbaren Kompressionsblöcken können Muster entstehen.

[ReCaVSR-Quellcode und Modellgewichte](https://github.com/kopperx/ReCaVSR) · [INT8-Laufzeit und Lizenzhinweise](https://github.com/AmesianX/comfyui-recavsr)

## Einstellungen und Datenablage

Die persönlichen Einstellungen stehen in `settings.json`. Der gespeicherte Auftragsstand liegt in `paused-export.json`. Für die Fortsetzung eines gespeicherten Auftrags die Eingabedateien, das Ausgabeziel und die zugehörigen Ordner `.scalerina-resume-…/` unverändert lassen.

## Tastenkürzel

Mit Tab und Umschalt+Tab zwischen den Bedienelementen wechseln. Die Leertaste schaltet das fokussierte Kontrollkästchen um. F1 öffnet die Bedienhilfe.

## Fehlerbehebung

Bei fehlender Ausgabe zuerst den Zielpfad und den freien Speicherplatz prüfen. Bei abgebrochenen Downloads die Modellprüfung erneut aufrufen. Laufende Aufträge und unvollständige Übertragungen erhalten.

## Lizenzen und Quellen

Für den eigenen Programmcode und die eigene Dokumentation gilt die [MIT-Lizenz](LICENSE.txt). Für Komponenten und Modelle Dritter gelten deren jeweilige Bedingungen.

Lizenzhinweise im Ordner `licenses/`.

[Projektseite](https://github.com/muelli1975/Scalerina)
