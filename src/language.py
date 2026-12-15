"""Offline user-interface translations. Saved choices always use their original keys."""
import re
import tkinter as tk
from tkinter import ttk

LANGUAGES = {"de": "Deutsch", "en": "English"}
ENGLISH = {
    "Modelle vorab laden …": "Download models …",
    "Modelldownloads": "Model downloads",
    "Berechnung: {}": "Compute: {}",
    "Keine Auswahl": "No selection",
    "Modelldateien werden geprüft …": "Verifying model files …",
    "Laufzeit bereits eingerichtet": "Runtime already set up",
    "Laufzeit wird eingerichtet: {}": "Runtime setup required: {}",
    "Zusätzlicher Download": "Additional download",
    "Herunterladen": "Download",
    "Vorab-Laden mit Fehlern.": "Model download finished with errors.",
    "Modellhinweise": "Model notes",
    "Im Export": "In use for export",
    "Modelldownloads …": "Model downloads …",
    "Alle auswählen": "Select all",
    "Auswahl leeren": "Clear selection",
    "Vorab laden": "Download",
    "Ausblenden": "Hide",
    "Wird geprüft …": "Checking …",
    "Kein Download erforderlich": "No download required",
    "Weitere Downloadgröße unbekannt": "Additional download size unknown",
    "Einrichtung startet nach dem laufenden Export.": "Setup will start after the current export.",
    "Einrichtung abgeschlossen.": "Setup complete.",
    "Einrichtung abgebrochen. Teil-Downloads bleiben erhalten.": "Setup cancelled. Partial model downloads have been kept.",
    "Modelldownloads abbrechen und Scalerina schließen?": "Cancel model downloads and close Scalerina?",
    "Bildfolge wird geprüft …": "Checking frame sequence …",
    "Auftragsstand konnte nicht aktualisiert werden.": "Could not update saved progress.",
    "Quelle oder Einstellungen des gespeicherten Auftrags haben sich geändert.": "The saved source or settings have changed.",
    "Quelle": "Source", "Datei …": "File …", "Ordner …": "Folder …",
    "Videoordner wählen": "Select a video folder",
    "Ordnerstapel": "Folder batch", "Alle Videos im Ordner": "All videos in the folder",
    "Der Ordner enthält keine unterstützten Videos.": "The folder contains no supported videos.",
    "Bitte eine vorhandene Videodatei oder einen Ordner auswählen.": "Select an existing video or folder.",
    "Nach dem Export": "After export", "Nichts tun": "Do nothing",
    "Scalerina beenden": "Close Scalerina", "Computer herunterfahren": "Shut down computer",
    "Das Betriebssystem hat das Herunterfahren abgelehnt.": "The operating system declined the shutdown.",
    "Export erfolgreich. Computer wird in {} Sekunden heruntergefahren.":
        "Export complete. The computer will shut down in {} seconds.",
    "Herunterfahren angefordert …": "Shutdown requested …",
    "Herunterfahren nicht möglich: {}": "Could not shut down: {}",
    "Realfilm und Digitalvideo": "Live action and digital video",
    "Schnelle Allrounder": "Fast general-purpose models",
    "Saubere Aufnahmen": "Clean footage",
    "Kleine und komprimierte Vorlagen": "Low-resolution and compressed sources",
    "Bereinigung bei Originalgröße": "Restoration at original size",
    "Detailrekonstruktion": "Detail reconstruction", "Zeichnungen und Anime": "Animation and illustrations",
    "Generative Videorestaurierung": "Generative video restoration",
    "Variable Bildrate → Export mit konstanter Bildrate": "Variable frame rate → constant frame rate export",

    "Dauer unbekannt": "Duration unknown",
    "Portable Testversion": "Portable preview", "Testversion": "Preview",
    "Videodatei": "Video file", "Ausgabeordner": "Output folder", "Auswählen …": "Browse …",
    "Verfahren": "Method", "Zielgröße": "Target size", "Videoqualität": "Video quality",
    "Gerät": "Device", "Zweiter KI-Durchlauf": "Second AI pass", "Seitenverhältnis": "Aspect ratio",
    "Ungültiger Ausschnitt.": "Invalid crop.", "Zurücksetzen": "Reset",
    "Ausschnitt wählen …": "Choose crop …", "Testausschnitt": "Test clip", "Länge": "Length",
    "Ganzes Video": "Entire video", "Rechenzeit": "Processing time", "Ausgabe": "Output",
    "Pausieren": "Pause", "Fortsetzen": "Resume",
    "Pausieren wird vorbereitet …": "Pausing export …",
    "Auftrag wird gesichert …": "Saving export …",
    "Jetzt beenden": "Close now",
    "Letzter Sicherungsstand bleibt erhalten …": "Keeping the last saved checkpoint …",
    "NVEncC schreibt keine fortsetzbaren MP4-Fragmente.": "NVEncC is not writing resumable MP4 fragments.",
    "NVEncC hat kein vollständiges MP4-Fragment geschrieben.": "NVEncC did not write a complete MP4 fragment.",
    "Export pausiert": "Export paused",
    "Export wird fortgesetzt …": "Resuming export …",
    "Der Export konnte nicht pausiert werden.": "The export could not be paused.",
    "Ein Auftrag ist gespeichert.": "An export job is saved.",
    "Das gespeicherte Verfahren ist nicht verfügbar.": "The saved export settings are unavailable.",
    "Gespeicherten Auftrag verwerfen und neu starten?": "Discard the saved export and start a new one?",
    "Auftrag speichern und Scalerina schließen? Fertige Videos und gesicherte Bilder bleiben erhalten.":
        "Save the export and close Scalerina? Completed videos and saved frames will be kept.",
    "Gespeicherter Auftrag konnte nicht entfernt werden.": "The saved export could not be removed.",
    "Abbrechen": "Cancel", "Sehr hoch": "Very high", "Hoch": "High", "Ausgewogen": "Balanced",
    "Kompakt": "Compact", "Automatisch (Quelle)": "Automatic (source)", "Benutzerdefiniert …": "Custom …",
    "Anpassen": "Stretch", "Beschneiden": "Crop", "Bereit": "Ready", "Ausschnitt wählen": "Choose crop",
    "Zeitformat HH:MM:SS": "Time format HH:MM:SS",
    "Bitte eine vorhandene Videodatei auswählen.": "Select an existing video file.",
    "Bitte eine Länge größer als 00:00:00 eingeben.": "Enter a length greater than 00:00:00.",
    "Die Startzeit liegt hinter dem Videoende.": "The start time is past the end of the video.",
    "Einstellungen konnten nicht gespeichert werden.": "Could not save settings.",
    "Videodatei öffnen": "Open video file", "Alle Dateien": "All files", "Ausgabeordner wählen": "Choose output folder",
    "Abgebrochen": "Canceled", "Programm wird beendet …": "Closing application …",
    "Laufenden Auftrag abbrechen und Scalerina schließen?": "Cancel the current job and close Scalerina?",
    "Video wird geprüft …": "Inspecting video …", "Halbbilder": "Interlaced",
    "Bitte eine gültige Videoqualität auswählen.": "Select a valid video quality.",
    "Bitte Zeiten im Format HH:MM:SS und eine Länge größer als 00:00:00 eingeben.":
        "Enter times as HH:MM:SS and a length greater than 00:00:00.",
    "Export wird vorbereitet …": "Preparing export …", "Wartet …": "Waiting …",
    "Export fehlgeschlagen.": "Export failed.", "Wird verarbeitet …": "Processing …",
    "Fehler · Doppelklick für Details": "Error · Double-click for details", "Export fertig": "Export complete",
    "Protokoll öffnen": "Open log", "Schließen": "Close", "Wird abgebrochen …": "Canceling …",
    "Zeitposition": "Time position", "Ein fester Ausschnitt gilt für das gesamte Video.": "The same crop applies to the entire video.",
    "Zentrieren": "Center", "Übernehmen": "Apply", "Kontrollbild wird geladen …": "Loading preview frame …",
    "Bitte eine gültige Zeitposition im gewählten Videoabschnitt eingeben (HH:MM:SS).":
        "Enter a valid time within the selected clip (HH:MM:SS).",
    "CPU verarbeitet und kodiert das Video ohne Grafikkarte.": "CPU mode processes and encodes the video without a graphics card.",
    "Automatisch berücksichtigt das in der Datei hinterlegte Seitenverhältnis. Eine feste Vorgabe kann falsche Bildproportionen korrigieren oder einen Beschnitt bestimmen.":
        "Automatic uses the aspect ratio stored in the file. A fixed ratio can correct distorted proportions or define a crop.",
    "Verarbeitet das bereits vergrößerte Bild erneut mit demselben Modell. Nur verfügbar, wenn die Zielgröße über der Ausgabe des ersten Durchlaufs liegt. Kann Details stärker betonen, aber auch Bildfehler verstärken. Benötigt deutlich mehr Rechenzeit.":
        "Processes the enlarged image again with the same model. Available when the target exceeds the output of the first pass. Can emphasize detail and artifacts. Takes substantially longer.",
    "Anpassen: Streckt oder staucht das vollständige Bild auf das gewählte Seitenverhältnis.\n\nBeschneiden: Behält die Bildproportionen bei und entfernt überstehende Bildbereiche. Über ‚Ausschnitt wählen …‘ lassen sich Position und Größe ändern.":
        "Stretch fits the entire image to the selected aspect ratio.\n\nCrop preserves the proportions and trims the edges. Use ‘Choose crop …’ to move or resize the crop.",
    "Fehler bei der Ausführung.": "Execution failed.", "Die Datei enthält keine abspielbare Videospur.": "The file contains no playable video stream.",
    "Die Bildrate der Videospur konnte nicht ermittelt werden.": "Could not determine the frame rate.",
    "Die Tonspur fehlt in der Ausgabe.": "The audio stream is missing from the output.",
    "MP4 wird gespeichert …": "Saving MP4 …", "FFmpeg-Eingabe": "FFmpeg input",
    "TensorRT-Engine wird vorbereitet …": "Preparing TensorRT engine …", "2 KI-Durchläufe": "2 AI passes",
    "Der gewählte Ausschnitt enthält keine Frames.": "The selected clip contains no frames.",
    "Die CPU-Verarbeitung hat nicht alle Eingabeframes ausgegeben.": "CPU processing did not return all input frames.",
    "Für dieses Video ist keine freie Dateinummer verfügbar.": "No unused file number is available for this video.",
    "Bitte eine gültige Zielgröße auswählen.": "Select a valid target size.",
    "Die Ausgabegröße liegt außerhalb von 64–4096 px je Seite.": "Each output dimension must be between 64 and 4096 px.",
    "Startzeit und Länge des Ausschnitts prüfen.": "Check the start time and clip length.",
    "Scalerina verarbeitet progressive SDR-Videos. HDR und Halbbildmaterial bitte vorab umwandeln.":
        "Scalerina processes progressive SDR video. Convert HDR or interlaced footage first.",
    "Bitte ein Verfahren auswählen.": "Select a method.",
    "Bitte ein gültiges Verarbeitungsgerät auswählen.": "Select a valid processing device.",
    "Bitte das Seitenverhältnis als Breite:Höhe eingeben, z. B. 4:3 oder 2,39:1.": "Enter the aspect ratio as width:height, e.g. 4:3 or 2.39:1.",
    "Breite und Höhe des Seitenverhältnisses müssen größer als null sein.": "Both aspect ratio dimensions must be greater than zero.",
    "Bitte ein gültiges Seitenverhältnis und eine Anpassung auswählen.": "Select a valid aspect ratio and adjustment.",
    "Die Position des Ausschnitts ist ungültig.": "Invalid crop position.",
    "FlashVSR+ Turbo benötigt eine NVIDIA-GPU.": "FlashVSR+ Turbo requires an NVIDIA GPU.",
    "FlashVSR+ Turbo benötigt eine CUDA-fähige NVIDIA-GPU und einen aktuellen NVIDIA-Treiber.": "FlashVSR+ Turbo requires a CUDA-capable NVIDIA GPU and a recent NVIDIA driver.",
    "FlashVSR+ Turbo benötigt eine GPU mit BF16-Unterstützung.": "FlashVSR+ Turbo requires a GPU with BF16 support.",
    "Ausschnitt wird vorbereitet …": "Preparing the selected clip …",
    "MP4 wird kodiert …": "Encoding the MP4 …",
    "CUDA wird gestartet …": "Starting CUDA …",
    "Video wird berechnet …": "Processing video …",
    "Video wird berechnet und kodiert …": "Processing and encoding video …",
    "MP4 wird abgeschlossen …": "Finalizing the MP4 …",
    "MP4-Index wird geschrieben …": "Writing the MP4 index …",
    "Tonspur wird kodiert …": "Encoding the audio track …",
    "FFmpeg meldet beim Speichern der MP4 keinen Fortschritt mehr.":
        "FFmpeg stopped making progress while saving the MP4.",
    "Quelldatei wird geprüft …": "Checking the source file …",
    "Einrichtung läuft …": "Setting up …",
    "Vorbereiteter Ausschnitt wird geprüft …": "Checking the prepared clip …",
    "Zwischenvideo wird abgeschlossen …": "Finalizing the intermediate video …",
    "Zwischenvideo wird geprüft …": "Checking the intermediate video …",
    "Tonspur wird hinzugefügt …": "Adding the audio track …",
    "Ausgabedatei wird geprüft …": "Checking the output file …",
    "Zwischendateien werden entfernt …": "Removing temporary files …",
    "Ausgabedatei wird abgelegt …": "Moving the finished file into place …",
    "Downloads und Einrichtung": "Downloads and setup",
    "Für den gewählten Export werden zusätzliche Dateien benötigt.":
        "The selected export requires additional files.",
    "Jetzt herunterladen und einrichten?": "Download and set up now?",
    "Downloadgröße noch unbekannt": "Download size not yet known",
    "Bis zu {}": "Up to {}",
    "Python-Pakete und Modellcode": "Python packages and model code",
    "Modellgewichte": "Model weights",
    "ONNX- und TensorRT-Laufzeit": "ONNX and TensorRT runtime",
    "Python-Laufzeit wird vorbereitet …": "Preparing the Python runtime …",
    "Paketinstallation wird vorbereitet …": "Preparing package installation …",
    "PyTorch mit CUDA wird geladen …": "Downloading PyTorch with CUDA …",
    "Weitere Python-Pakete werden geladen …": "Downloading additional Python packages …",
    "Pakete werden installiert …": "Installing packages …",
    "Modellcode wird geladen …": "Downloading model code …",
    "Modellcode wird entpackt …": "Extracting model code …",
    "Laufzeit wird geprüft …": "Checking the runtime …",
    "Modellgewichte werden geladen …": "Downloading model weights …",
    "Modell wird geladen …": "Loading the model …",
    "Diese Videoverfahren benötigen eine NVIDIA-GPU.": "These video methods require an NVIDIA GPU.",
    "Die mitgelieferte Python-Laufzeit fehlt.": "The bundled Python runtime is missing.",
    "Im Upstream-Archiv fehlt der Modellcode.": "The upstream archive is missing the model code.",
    "Der Download der Modellgewichte ist unvollständig.": "The model weights download is incomplete.",
    "Das Modell hat nicht alle Eingabeframes ausgegeben.": "The model did not return all input frames.",
    "FlashVSR+ Turbo hat nicht alle Eingabeframes in der erwarteten Größe ausgegeben.": "FlashVSR+ Turbo did not return all input frames at the expected size.",
    "bsdtar fehlt.": "bsdtar is missing.", "Der Download ist unvollständig.": "The download is incomplete.",
    "Windows stellt tar.exe für die portable Einrichtung nicht bereit.": "Windows tar.exe is unavailable for portable setup.",
    "NVEncC wird eingerichtet …": "Setting up NVEncC …",
    "ONNX- und TensorRT-Laufzeit wird eingerichtet …": "Setting up ONNX and TensorRT runtimes …",
    "Der Server meldet eine abweichende Dateigröße.": "The server reported an unexpected file size.",
    "Der Server liefert einen ungültigen Downloadbereich.": "The server returned an invalid download range.",
    "Der Server hat den angeforderten Downloadbereich nicht bestätigt.": "The server did not confirm the requested download range.",
    "Der Download ist größer als erwartet.": "The download is larger than expected.",
    "Die SHA-256-Prüfsumme stimmt nicht.": "SHA-256 checksum mismatch.",
    "Windows konnte das Download-Zertifikat nicht prüfen.": "Windows could not verify the download certificate.",
    "Das Modell muss RGB-Daten als FP32 verarbeiten.": "The model must process FP32 RGB data.",
    "Die mitgelieferte CPU-Laufzeit konnte nicht geladen werden.": "Could not load the bundled CPU runtime.",
    "FFmpeg hat ein unvollständiges Bild geliefert.": "FFmpeg returned an incomplete frame.",
    "Das CPU-Modell hat ein ungültiges Ausgabebild geliefert.": "The CPU model returned an invalid frame.",
}

# Worker events carry formatted messages. Only translate complete known templates.
TEMPLATES = (
    ("Video {} von {}", "Video {} of {}"),
    ("Noch ca. {}", "About {} left"), ("{} fertig, {} fehlgeschlagen", "{} completed, {} failed"),
    ("{} Exporte fertig", "{} exports completed"), ("{} / ca. {} Frames", "{} / approx. {} frames"),
    ("{} statt {} Frames", "{} instead of {} frames"), ("{} Frames", "{} frames"), ("{} FPS", "{} FPS"),
    ("Ausschnitt: {} × {} px · Griffe ziehen, um die Größe zu ändern. Innen ziehen, um den Rahmen zu verschieben.",
     "Crop: {} × {} px · Drag handles to resize. Drag inside to move the frame."),
    ("Ausschnitt {} × {}", "Crop {} × {}"), ("Angepasst {} × {}", "Adjusted {} × {}"),
    ("Kontrollbild konnte nicht geladen werden: {}", "Could not load preview frame: {}"),
    ("{} fehlt. Bitte die Programm-ZIP vollständig entpacken.", "{} is missing. Extract the entire program ZIP."),
    ("{}: Zeitlimit der Analyse überschritten.", "{}: Analysis timed out."),
    ("Die Zielhöhe muss über der Eingangshöhe von {} px liegen.", "Target height must exceed the input height of {} px."),
    ("Unbekanntes Verfahren: {}.", "Unknown method: {}."),
    ("{} ergibt {} × {} px. Scalerina gibt bis zu 4096 px je Seite aus. Bitte eine kleinere Zielgröße wählen.",
     "{} produces {} × {} px. Scalerina outputs up to 4096 px per side. Select a smaller target."),
    ("NVEncC konnte TensorRT für {} nicht aktivieren. Details stehen im Exportprotokoll.", "NVEncC could not enable TensorRT for {}. See the export log."),
    ("{}-Modell wird geladen …", "Loading {} model …"), ("{} wird geprüft …", "Verifying {} …"),
    ("{} wird geladen …", "Downloading {} …"), ("{} wird eingerichtet …", "Setting up {} …"),
    ("{} Byte geladen", "{} Byte downloaded"), ("{} kB geladen", "{} kB downloaded"),
    ("{} MB geladen", "{} MB downloaded"), ("{} GB geladen", "{} GB downloaded"), ("Download wird erneut versucht ({}/3) …", "Retrying download ({}/3) …"),
    ("Windows konnte das Download-Zertifikat für {} nicht prüfen.", "Windows could not verify the download certificate for {}."),
    ("Der Server liefert {} anstelle der erwarteten Datei.", "The server returned {} instead of the expected file."),
    ("Unerwarteter HTTP-Status {}.", "Unexpected HTTP status {}."),
    ("Im NVEncC-Archiv fehlen Laufzeitdateien: {}.", "Runtime files are missing from the NVEncC archive: {}."),
    ("Das mitgelieferte Modell {} fehlt. Die ZIP bitte vollständig entpacken.", "The bundled model {} is missing. Extract the entire ZIP."),
    ("Die Prüfsumme des mitgelieferten Modells {} stimmt nicht.", "Checksum mismatch for bundled model {}."),
    ("Auflösung {} statt {} px", "resolution {} instead of {} px"),
    ("Bildrate {} statt {} fps", "frame rate {} instead of {} fps"),
)
PATTERNS = [(re.compile("(.*?)".join(map(re.escape, source.split("{}")))), target) for source, target in TEMPLATES]
_current = "de"


def set_language(code):
    global _current
    _current = code if code in LANGUAGES else "de"
    return _current


def translate(text):
    if _current == "de" or not text:
        return text
    if text in ENGLISH:
        return ENGLISH[text]
    if text.startswith("Exportprüfung fehlgeschlagen: "):
        checks = text.removeprefix("Exportprüfung fehlgeschlagen: ").removesuffix(".")
        return "Export verification failed: " + "; ".join(translate(part) for part in checks.split("; ")) + "."
    for pattern, target in PATTERNS:
        match = pattern.fullmatch(text)
        if match and (" · " not in text or text.startswith("Ausschnitt: ")):
            values = match.groups()
            if target == "{} FPS":
                values = tuple(value.replace(",", ".") for value in values)
            return target.format(*values)
    if " · " in text:
        return " · ".join(translate(part) for part in text.split(" · "))
    return text


class DisplayText(tk.StringVar):
    def __init__(self, value=""):
        self.original = value
        super().__init__(value=translate(value))

    def set(self, value):
        self.original = value
        super().set(translate(value))

    def refresh(self):
        self.set(self.original)


class ChoiceLabels:
    """Keep display labels independent of the values used by the export engine."""
    def __init__(self, combo, canonical, values):
        self.combo, self.canonical, self.values = combo, canonical, tuple(values)
        self.display = tk.StringVar(master=combo)
        combo.configure(textvariable=self.display)
        combo.bind("<<ComboboxSelected>>", self.selected, add="+")
        canonical.trace_add("write", self.refresh)
        self.refresh()

    def selected(self, _event):
        index = self.combo.current()
        if index >= 0:
            self.canonical.set(self.values[index])

    def refresh(self, *_):
        self.combo.configure(values=tuple(translate(v) for v in self.values))
        self.display.set(translate(self.canonical.get()))


def static_labels(container):
    """Record original labels, including CTk checkboxes, without traversing their internals."""
    labels = []
    for widget in container.winfo_children():
        if isinstance(widget, ttk.Frame):
            labels.extend(static_labels(widget))
        elif isinstance(widget, (ttk.Label, ttk.Button)) or widget.__class__.__name__ == "CTkCheckBox":
            text = str(widget.cget("text"))
            if text in ENGLISH:
                labels.append((widget, text))
    return labels
