"""Scalerina desktop application."""
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import filedialog, messagebox, ttk

from engine import (APP_DIR, ROOT, Cancelled, DEFAULT_QUALITY, JobError, ModelResult, QUALITY_LEVELS,
                    inspect_export, output_size, prepare_video, probe, run_job, second_pass_available)
from framing import ADJUSTMENTS, ASPECT_CHOICES, Framing, parse_ratio
from crop_preview import CropPreview
from language import ChoiceLabels, DisplayText, LANGUAGES, set_language, static_labels, translate
from model_hints import ModelHints
from setup_backend import provision
from theme import (APP_BG as BG, BORDER, GOLD_LIGHT as LIGHT, MUTED, PANEL_BG, TEXT,
                   apply_theme, checkbox, set_control_state)
from titlebar import install_tk_titlebars
from workflows import CPU_DEVICE, GPU_DEVICE, METHODS, methods_for_device, model_name

VERSION = "0.1"
DEVICES = (GPU_DEVICE, CPU_DEVICE) if os.name == "nt" else (CPU_DEVICE,)
HEIGHTS = ("2×", "4×", "720", "1080", "1440", "2160")
SETTINGS = APP_DIR / "settings.json"
RUN_LOG_NAME = re.compile(r"(?:Export|ComfyUI)-(\d{8}-\d{6}-\d{6})\.log")
SECOND_PASS_TIP = (
    "Verarbeitet das bereits vergrößerte Bild erneut mit demselben Modell. "
    "Nur verfügbar, wenn die Zielgröße über der Ausgabe des ersten Durchlaufs liegt. "
    "Kann Details stärker betonen, aber auch Bildfehler verstärken. "
    "Benötigt deutlich mehr Rechenzeit."
)
ADJUSTMENT_TIP = (
    "Anpassen: Streckt oder staucht das vollständige Bild auf das gewählte Seitenverhältnis.\n\n"
    "Beschneiden: Behält die Bildproportionen bei und entfernt überstehende Bildbereiche. "
    "Über ‚Ausschnitt wählen …‘ lassen sich Position und Größe ändern."
)


class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text = widget, text
        self.root = widget.winfo_toplevel()
        self.timer = self.window = None
        widget.bind("<Enter>", self.schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")
        widget.bind("<Destroy>", self.hide, add="+")

    def schedule(self, _event=None):
        self.hide()
        self.timer = self.root.after(500, self.show)

    def show(self):
        self.timer = None
        if not self.widget.winfo_exists():
            return
        window = self.window = tk.Toplevel(self.widget, background=PANEL_BG)
        window.withdraw()
        window.overrideredirect(True)
        window.wm_attributes("-topmost", True)
        frame = tk.Frame(window, background=PANEL_BG, highlightbackground=BORDER, highlightthickness=1)
        frame.pack()
        tk.Label(frame, text=translate(self.text), background=PANEL_BG, foreground=TEXT,
                 justify="left", wraplength=360, padx=10, pady=7).pack()
        window.update_idletasks()
        x = min(self.widget.winfo_rootx(), window.winfo_screenwidth() - window.winfo_reqwidth() - 8)
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 7
        if y + window.winfo_reqheight() > window.winfo_screenheight():
            y = self.widget.winfo_rooty() - window.winfo_reqheight() - 7
        window.geometry(f"+{max(0, x)}+{max(0, y)}")
        window.deiconify()

    def hide(self, _event=None):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.window is not None:
            window, self.window = self.window, None
            window.destroy()


def load_settings():
    try:
        data = json.loads(SETTINGS.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def parse_duration(value):
    match = re.fullmatch(r"(\d{2,}):([0-5]\d):([0-5]\d(?:[.,]\d{1,3})?)", value.strip())
    if not match:
        raise ValueError("Zeitformat HH:MM:SS")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds.replace(",", "."))


def format_duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def prune_run_logs(folder, active_run):
    grouped = {}
    for path in folder.iterdir():
        match = RUN_LOG_NAME.fullmatch(path.name)
        if match and not path.is_symlink() and path.is_file():
            grouped.setdefault(match[1], []).append(path)
    previous = sorted(run for run in grouped if run != active_run)
    for run in previous[:-9]:
        for path in grouped[run]:
            path.unlink(missing_ok=True)


def open_path(path):
    if os.name == "nt":
        if path.suffix.lower() == ".log":
            cmd = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "notepad.exe"
            subprocess.Popen([str(cmd), str(path)])
        else:
            os.startfile(str(path))
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


class App:
    def __init__(self, root):
        self.root = root
        if os.name == "nt":
            root.iconbitmap(default=str(ROOT / "assets" / "scalerina.ico"))
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.probe_cancel = threading.Event()
        self.source_video = None
        self.probed_source = None
        self.crop_rect = None
        self.crop_preview = None
        self.busy = False
        self.running_method = None
        self.closing = False
        self.log_folder = APP_DIR / "logs"
        self.export_log = None
        self.setup_started = None
        self.settings = load_settings()
        self.language = set_language(self.settings.get("language"))
        self.source = tk.StringVar()
        self.output = tk.StringVar(value=self.settings.get("output", ""))
        preview = (ROOT / "portable_preview.json").is_file()
        saved_device = self.settings.get("device", DEVICES[0])
        self.device = tk.StringVar(value=saved_device if saved_device in DEVICES else DEVICES[0])
        self.method_labels = {}
        self.default_method = "purephoto" if preview else next(iter(METHODS))
        saved_method = self.settings.get("method", METHODS[self.default_method].name)
        self.method = tk.StringVar(value=saved_method)
        self.height = tk.StringVar(value=self.settings.get("height", "1080"))
        if self.height.get() not in HEIGHTS:
            self.height.set("1080")
        saved_quality = self.settings.get("quality", DEFAULT_QUALITY)
        if saved_quality == 28:
            saved_quality = QUALITY_LEVELS["Kompakt"]
        self.quality = tk.StringVar(value=next((label for label, value in QUALITY_LEVELS.items()
                                             if value == saved_quality), next(iter(QUALITY_LEVELS))))
        self.start = tk.StringVar(value="00:00:00")
        self.length = tk.StringVar(value="00:00:10")
        self.full = tk.BooleanVar(value=False)
        self.second_pass = tk.BooleanVar(value=False)
        saved_aspect = self.settings.get("aspect", ASPECT_CHOICES[0])
        self.aspect = tk.StringVar(value=saved_aspect if saved_aspect in ASPECT_CHOICES else ASPECT_CHOICES[0])
        self.custom_aspect = tk.StringVar(value=self.settings.get("custom_aspect", ""))
        saved_adjustment = self.settings.get("adjustment", ADJUSTMENTS[0])
        self.adjustment = tk.StringVar(value=saved_adjustment if saved_adjustment in ADJUSTMENTS else ADJUSTMENTS[0])
        self.info = DisplayText(value="")
        self.status = DisplayText(value="Bereit")
        self.remaining = DisplayText(value="")
        self.controls = []
        self.edition = "Portable Testversion" if preview else "Testversion"
        family = "Segoe UI" if os.name == "nt" else "DejaVu Sans"
        tkfont.nametofont("TkDefaultFont", root=root).configure(family=family, size=10)
        style = apply_theme(root)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Gold.TLabel", foreground=LIGHT)
        self.build()
        self.static_labels = static_labels(self.root)
        self.refresh_language()
        self.update_methods()
        self.source.trace_add("write", self.source_changed)
        self.device.trace_add("write", self.update_methods)
        self.method.trace_add("write", self.update_second_pass_state)
        self.height.trace_add("write", self.update_second_pass_state)
        self.aspect.trace_add("write", self.aspect_changed)
        self.custom_aspect.trace_add("write", self.aspect_changed)
        self.adjustment.trace_add("write", self.update_second_pass_state)
        self.update_second_pass_state()
        self.cut_state()
        for field in self.controls:
            if isinstance(field, ttk.Entry):
                field.configure(exportselection=False)
                field.bind("<FocusOut>", self.clear_selection, add="+")
            if isinstance(field, ttk.Combobox):
                field.bind("<<ComboboxSelected>>", self.clear_selection, add="+")
        root.bind("<Button-1>", self.leave_field_on_click, add="+")
        root.update_idletasks()
        root.minsize(max(690, root.winfo_reqwidth()), max(443, root.winfo_reqheight()))
        root.geometry(f"750x{max(453, root.winfo_reqheight())}")
        install_tk_titlebars(root)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def button(self, parent, label, command, column, row, **kwargs):
        widget = ttk.Button(parent, text=label, command=command, style=kwargs.pop("style", "TButton"))
        widget.grid(column=column, row=row, **kwargs)
        return widget

    def path_row(self, parent, row, label, value, choose, change=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=4)
        entry = ttk.Entry(parent, textvariable=value)
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        button = self.button(parent, "Auswählen …", choose, 2, row, padx=(7, 0), sticky="ew")
        if change:
            entry.bind("<Return>", change)
            entry.bind("<FocusOut>", change)
        self.controls += [entry, button]

    def build(self):
        body = ttk.Frame(self.root, padding=(20, 13, 20, 13))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(4, weight=1)

        top = ttk.Frame(body)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        ttk.Label(top, text="Scalerina", foreground=LIGHT,
                  font=("Segoe UI" if os.name == "nt" else "DejaVu Sans", 20)).pack(side="left")

        self.language_name = tk.StringVar(value=LANGUAGES[self.language])
        selector = ttk.Combobox(top, textvariable=self.language_name, values=tuple(LANGUAGES.values()),
                                width=9, state="readonly")
        selector.pack(side="right")
        selector.bind("<<ComboboxSelected>>", self.change_language)
        self.controls.append(selector)

        paths = ttk.Frame(body)
        paths.grid(row=1, column=0, sticky="ew")
        paths.columnconfigure(1, weight=1)
        self.path_row(paths, 0, "Videodatei", self.source, self.pick_source, self.inspect)
        ttk.Label(paths, textvariable=self.info, style="Muted.TLabel").grid(row=1, column=1, sticky="w")
        self.path_row(paths, 2, "Ausgabeordner", self.output, self.pick_output)

        opts = ttk.Frame(body)
        opts.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        opts.columnconfigure(1, weight=1)
        ttk.Label(opts, text="Verfahren").grid(row=0, column=0, sticky="w", padx=(0, 13))
        self.method_combo = ttk.Combobox(opts, textvariable=self.method, state="readonly")
        self.model_hints = ModelHints(self.method_combo, lambda: self.method_labels.get(self.method.get()),
                                      lambda: self.language)
        self.model_hints.bind_combobox(lambda: tuple(self.method_labels.values()))
        self.method_combo.grid(row=0, column=1, sticky="ew", padx=(0, 16))
        ttk.Label(opts, text="Zielgröße").grid(row=0, column=2, padx=(0, 6))
        height = ttk.Combobox(opts, textvariable=self.height, values=HEIGHTS,
                              state="readonly", width=7)
        height.grid(row=0, column=3)
        self.height_unit = tk.StringVar(value="px")
        ttk.Label(opts, textvariable=self.height_unit, width=2).grid(row=0, column=4, padx=(6, 0))
        self.height.trace_add("write", self.update_height_unit)
        self.update_height_unit()
        self.controls += [self.method_combo, height]
        ttk.Label(opts, text="Videoqualität").grid(row=1, column=0, sticky="w", padx=(0, 13), pady=(7, 0))
        quality_row = ttk.Frame(opts)
        quality_row.grid(row=1, column=1, columnspan=4, sticky="ew", pady=(7, 0))
        quality = ttk.Combobox(quality_row, textvariable=self.quality, values=tuple(QUALITY_LEVELS),
                               state="readonly", width=18)
        quality.pack(side="left")
        ttk.Label(quality_row, text="Gerät").pack(side="left", padx=(16, 6))
        device = ttk.Combobox(quality_row, textvariable=self.device, values=DEVICES, state="readonly", width=9)
        device.pack(side="left")
        self.device_tip = Tooltip(device, "CPU verarbeitet und kodiert das Video ohne Grafikkarte.")
        self.second_pass_box = checkbox(quality_row, "Zweiter KI-Durchlauf", variable=self.second_pass)
        self.second_pass_box.pack(side="left", padx=(18, 0))
        self.second_pass_tip = Tooltip(self.second_pass_box, SECOND_PASS_TIP)
        self.controls += [quality, device, self.second_pass_box]

        ttk.Label(opts, text="Seitenverhältnis").grid(row=2, column=0, sticky="w", padx=(0, 13), pady=(8, 0))
        self.aspect_row = ttk.Frame(opts)
        self.aspect_row.grid(row=2, column=1, columnspan=4, sticky="ew", pady=(8, 0))
        self.aspect_combo = ttk.Combobox(self.aspect_row, textvariable=self.aspect,
                                         values=ASPECT_CHOICES, state="readonly", width=20)
        self.aspect_combo.pack(side="left")
        self.custom_aspect_entry = ttk.Entry(self.aspect_row, textvariable=self.custom_aspect, width=9)
        self.adjust_combo = ttk.Combobox(self.aspect_row, textvariable=self.adjustment,
                                         values=ADJUSTMENTS, state="readonly", width=12)
        self.adjust_combo.pack(side="left", padx=(8, 0))
        self.choices = (ChoiceLabels(quality, self.quality, QUALITY_LEVELS),
                        ChoiceLabels(self.aspect_combo, self.aspect, ASPECT_CHOICES),
                        ChoiceLabels(self.adjust_combo, self.adjustment, ADJUSTMENTS))
        self.crop_button = ttk.Button(self.aspect_row, text="Ausschnitt wählen …", command=self.choose_crop)
        self.crop_button.pack(side="left", padx=(8, 0))
        self.aspect_tip = Tooltip(self.aspect_combo,
            "Automatisch berücksichtigt das in der Datei hinterlegte Seitenverhältnis. "
            "Eine feste Vorgabe kann falsche Bildproportionen korrigieren oder einen Beschnitt bestimmen.")
        self.adjust_tip = Tooltip(self.adjust_combo, ADJUSTMENT_TIP)
        self.controls += [self.aspect_combo, self.custom_aspect_entry, self.adjust_combo, self.crop_button]

        cut = ttk.Frame(body)
        cut.grid(row=3, column=0, sticky="ew", pady=(9, 10))
        ttk.Label(cut, text="Testausschnitt").pack(side="left", padx=(0, 13))
        ttk.Label(cut, text="Start").pack(side="left", padx=(0, 5))
        self.start_entry = ttk.Entry(cut, textvariable=self.start, width=11)
        self.start_entry.pack(side="left", padx=(0, 13))
        ttk.Label(cut, text="Länge").pack(side="left", padx=(0, 5))
        self.length_entry = ttk.Entry(cut, textvariable=self.length, width=11)
        self.length_entry.pack(side="left", padx=(0, 14))
        full = checkbox(cut, "Ganzes Video", variable=self.full, command=self.cut_state)
        full.pack(side="left")
        self.controls += [self.start_entry, self.length_entry, full]
        ttk.Label(cut, text="MP4 · H.264", style="Muted.TLabel").pack(side="right")

        self.results = ttk.Treeview(body, columns=("model", "time", "out"), show="headings", height=3)
        self.results.heading("model", text="Verfahren")
        self.results.heading("time", text="Rechenzeit")
        self.results.heading("out", text="Ausgabe")
        self.results.column("model", width=285, minwidth=202, stretch=False)
        self.results.column("time", width=89, anchor="center", stretch=False)
        self.results.column("out", width=319, minwidth=190)
        self.results.grid(row=4, column=0, sticky="nsew")
        self.results.bind("<Double-1>", self.show_result)
        self.result_details = {}
        self.result_labels = {}

        status = ttk.Frame(body)
        status.grid(row=5, column=0, sticky="ew", pady=(8, 5))
        status.columnconfigure(0, weight=1)
        ttk.Label(status, textvariable=self.status, style="Gold.TLabel", width=1).grid(row=0, column=0, sticky="ew")
        ttk.Label(status, textvariable=self.remaining, style="Muted.TLabel").grid(row=0, column=1, sticky="e")
        self.bar = ttk.Progressbar(body, mode="determinate", maximum=100)
        self.bar.grid(row=6, column=0, sticky="ew")

        footer = ttk.Frame(body)
        footer.grid(row=7, column=0, sticky="ew", pady=(10, 0))
        self.export_button = ttk.Button(footer, text="Start", command=self.start_export, style="Primary.TButton")
        self.export_button.pack(side="right")
        self.cancel_button = ttk.Button(footer, text="Abbrechen", command=self.stop, state="disabled")
        self.cancel_button.pack(side="right", padx=(0, 7))

    def change_language(self, _event=None):
        code = next(code for code, label in LANGUAGES.items() if label == self.language_name.get())
        self.language = set_language(code)
        self.refresh_language()
        self.persist()

    def refresh_language(self):
        self.root.title(f"Scalerina {VERSION} · {translate(self.edition)}")
        for widget, text in self.static_labels:
            widget.configure(text=translate(text))
        for choices in self.choices:
            choices.refresh()
        for column, label in (("model", "Verfahren"), ("time", "Rechenzeit"), ("out", "Ausgabe")):
            self.results.heading(column, text=translate(label))
        for item, label in self.result_labels.items():
            self.results.set(item, "out", translate(label))
        for field in (self.info, self.status, self.remaining):
            field.refresh()
        self.model_hints.hide()
        for tip in (self.device_tip, self.second_pass_tip, self.aspect_tip, self.adjust_tip):
            tip.hide()
        if self.crop_preview is not None:
            self.crop_preview.refresh_language()

    def result_status(self, item, text):
        self.result_labels[item] = text
        self.results.set(item, "out", translate(text))

    def update_height_unit(self, *_):
        self.height_unit.set("" if self.height.get() in {"2×", "4×"} else "px")

    def source_changed(self, *_):
        self.probe_cancel.set()
        self.source_video = self.probed_source = None
        self.crop_rect = None
        self.info.set("")
        self.update_second_pass_state()

    def aspect_changed(self, *_):
        self.crop_rect = None
        self.update_second_pass_state()

    def current_framing(self):
        if self.aspect.get() == ASPECT_CHOICES[0]:
            return Framing(crop=self.crop_rect)
        try:
            value = self.custom_aspect.get() if self.aspect.get() == ASPECT_CHOICES[-1] else self.aspect.get()
            return Framing(parse_ratio(value), self.adjustment.get(), crop=self.crop_rect)
        except ValueError as exc:
            raise JobError(str(exc)) from exc

    def update_framing_controls(self):
        custom = self.aspect.get() == ASPECT_CHOICES[-1]
        if custom and not self.custom_aspect_entry.winfo_manager():
            self.custom_aspect_entry.pack(side="left", padx=(8, 0), before=self.adjust_combo)
        elif not custom:
            self.custom_aspect_entry.pack_forget()
        manual = self.aspect.get() != ASPECT_CHOICES[0]
        self.adjust_combo.configure(state="readonly" if manual and not self.busy else "disabled")
        self.custom_aspect_entry.configure(state="disabled" if self.busy else "normal")
        can_crop = self.source_video is not None and (not manual or self.adjustment.get() == "Beschneiden")
        try:
            self.current_framing()
        except JobError:
            can_crop = False
        self.crop_button.configure(state="normal" if can_crop and not self.busy else "disabled")

    def choose_crop(self):
        if self.busy or self.source_video is None:
            return
        if self.crop_preview is not None:
            self.crop_preview.dialog.lift()
            return
        try:
            framing = self.current_framing()
            if framing.ratio is not None and framing.mode != "Beschneiden":
                return
            source = Path(self.source.get().strip().strip('"')).expanduser().resolve()
            if not source.is_file():
                raise JobError("Bitte eine vorhandene Videodatei auswählen.")
            start = 0.0 if self.full.get() else parse_duration(self.start.get())
            duration = None if self.full.get() else parse_duration(self.length.get())
            if duration is not None and duration <= 0:
                raise ValueError("Bitte eine Länge größer als 00:00:00 eingeben.")
            if self.source_video.duration is not None and start >= self.source_video.duration:
                raise ValueError("Die Startzeit liegt hinter dem Videoende.")
        except (ValueError, JobError) as exc:
            messagebox.showerror(translate("Ausschnitt wählen"), translate(str(exc)), parent=self.root)
            return

        def apply_crop(rect):
            self.crop_rect = rect
            self.update_second_pass_state()

        self.crop_preview = CropPreview(self.root, source, self.source_video, framing, start, duration,
            apply_crop, lambda: setattr(self, "crop_preview", None), parse_duration, format_duration)

    def update_second_pass_state(self, *_):
        self.update_framing_controls()
        available = False
        if (self.source_video is not None
                and self.probed_source == self.source.get().strip().strip('"')):
            video = self.source_video
            try:
                height = self.height.get() if self.height.get() in {"2×", "4×"} else int(self.height.get())
                video = prepare_video(self.source_video, self.current_framing())
                size = output_size(video, height)
                available = second_pass_available(video, size, self.methods()[0])
            except (ValueError, KeyError, JobError):
                pass
            self.update_source_info(self.source_video, video)
        if not available and not self.busy:
            self.second_pass.set(False)
        set_control_state(self.second_pass_box, "normal" if available and not self.busy else "disabled")

    def update_methods(self, *_):
        selected = self.method.get()
        key = self.method_labels.get(selected, selected)
        device = self.device.get()
        self.method_labels = {
            model_name(method, device): method for method in methods_for_device(device)
        }
        self.method_combo.configure(values=tuple(self.method_labels), height=len(self.method_labels))
        labels = {method: name for name, method in self.method_labels.items()}
        if key not in labels:
            key = next((method for method, item in METHODS.items()
                        if selected in (item.name, model_name(method, CPU_DEVICE)) and method in labels),
                       self.default_method)
        self.method.set(labels[key])

    def persist(self):
        data = {
            "output": self.output.get().strip(), "method": self.method.get(), "height": self.height.get(),
            "device": self.device.get(), "language": self.language,
            "quality": QUALITY_LEVELS[self.quality.get()],
            "input_folder": self.settings.get("input_folder", ""),
            "aspect": self.aspect.get(), "custom_aspect": self.custom_aspect.get(),
            "adjustment": self.adjustment.get(),
        }
        temp = SETTINGS.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(SETTINGS)
        except OSError:
            self.status.set("Einstellungen konnten nicht gespeichert werden.")

    def pick_source(self):
        value = filedialog.askopenfilename(
            parent=self.root, title=translate("Videodatei öffnen"),
            initialdir=self.settings.get("input_folder") or str(Path.home()),
            filetypes=[("Videos", "*.mp4 *.mkv *.mov *.m4v *.avi *.wmv *.asf *.webm *.m2ts *.mts *.mpg *.mpeg"), (translate("Alle Dateien"), "*.*")],
        )
        if value:
            self.source.set(value)
            self.settings["input_folder"] = str(Path(value).parent)
            self.inspect()

    def pick_output(self):
        value = filedialog.askdirectory(parent=self.root, title=translate("Ausgabeordner wählen"),
                                        initialdir=self.output.get() or self.settings.get("input_folder") or str(Path.home()))
        if value:
            self.output.set(value)

    def methods(self):
        return (self.method_labels[self.method.get()],)

    def clear_selection(self, event):
        event.widget.selection_clear()

    def leave_field_on_click(self, event):
        target = event.widget
        focused = self.root.focus_get()
        if (isinstance(focused, ttk.Entry) and isinstance(target, tk.Misc)
                and target.winfo_toplevel() is self.root and not isinstance(target, ttk.Entry)):
            self.root.focus_set()

    def inspect(self, _event=None):
        value = self.source.get().strip().strip('"')
        if self.busy or not value:
            return
        self.probe_cancel.set()
        local_cancel = self.probe_cancel = threading.Event()
        self.info.set("Video wird geprüft …")

        def work():
            data = None
            try:
                data = probe(Path(value), local_cancel)
                message = ""
            except (OSError, ValueError, JobError) as exc:
                message = str(exc).splitlines()[0][:110]
            except Cancelled:
                return
            if not local_cancel.is_set():
                self.events.put(("info", value, message, data, local_cancel))
        threading.Thread(target=work, daemon=True).start()

    def update_source_info(self, source, prepared):
        size = f"{source.width} × {source.height}"
        if (prepared.width, prepared.height) != (source.width, source.height):
            label = "Ausschnitt" if prepared.geometry.crop else "Angepasst"
            size += f" · {label} {prepared.width} × {prepared.height}"
        duration = f" · {format_duration(source.duration)}" if source.duration is not None else ""
        flags = " · HDR" if source.hdr else " · Halbbilder" if source.interlaced else ""
        self.info.set(f"{size} · {float(source.fps):.3f} fps{duration}{flags}")

    def cut_state(self):
        state = "disabled" if self.busy or self.full.get() else "normal"
        self.start_entry.configure(state=state)
        self.length_entry.configure(state=state)

    def set_busy(self, active):
        self.busy = active
        if active and isinstance(self.root.focus_get(), ttk.Entry):
            self.root.focus_set()
        for widget in self.controls:
            state = "disabled" if active else "readonly" if isinstance(widget, ttk.Combobox) else "normal"
            set_control_state(widget, state)
        self.cut_state()
        self.update_second_pass_state()
        self.export_button.configure(state="disabled" if active else "normal")
        self.cancel_button.configure(state="normal" if active else "disabled")

    def start_export(self):
        if self.busy:
            return
        value = self.source.get().strip().strip('"')
        source = Path(value).expanduser().resolve()
        try:
            if not value or not source.is_file():
                raise JobError("Bitte eine vorhandene Videodatei auswählen.")
            start = 0.0 if self.full.get() else parse_duration(self.start.get())
            duration = None if self.full.get() else parse_duration(self.length.get())
            if duration is not None and duration <= 0:
                raise ValueError
            height = self.height.get() if self.height.get() in {"2×", "4×"} else int(self.height.get())
            quality = QUALITY_LEVELS.get(self.quality.get())
            if quality is None:
                raise JobError("Bitte eine gültige Videoqualität auswählen.")
            methods = self.methods()
            device = self.device.get()
            second_pass = self.second_pass.get()
            framing = self.current_framing()
            dest = self.output.get().strip().strip('"')
            output = Path(dest).expanduser().resolve() if dest else source.parent / "output"
            self.log_folder.mkdir(exist_ok=True)
        except (ValueError, OverflowError):
            messagebox.showerror(translate("Testausschnitt"), translate("Bitte Zeiten im Format HH:MM:SS und eine Länge größer als 00:00:00 eingeben."), parent=self.root)
            return
        except (JobError, OSError) as exc:
            messagebox.showerror("Export", translate(str(exc)), parent=self.root)
            return
        self.persist()
        self.set_busy(True)
        self.status.set("Export wird vorbereitet …")
        self.remaining.set("")
        self.cancel.clear()
        self.results.delete(*self.results.get_children())
        self.result_details.clear()
        self.result_labels.clear()
        for method in methods:
            self.results.insert("", "end", iid=method, values=(model_name(method, device), "–", ""))
            self.result_status(method, "Wartet …")
        self.bar.configure(mode="indeterminate")
        self.bar.start(12)
        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        export_log = self.export_log = self.log_folder / f"Export-{name}.log"

        def work():
            logger = logging.getLogger("scalerina")
            logger.setLevel(logging.DEBUG)
            handler = None
            end = ""
            protocol = None
            try:
                handler = logging.FileHandler(export_log, encoding="utf-8")
                handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
                logger.addHandler(handler)
                try:
                    prune_run_logs(self.log_folder, name)
                except OSError as exc:
                    logger.warning("Ältere Laufprotokolle konnten nicht bereinigt werden · %s", exc)

                def update(*args):
                    self.events.put(("progress", *args))

                def approve_downloads(downloads):
                    reply = queue.Queue(maxsize=1)
                    self.events.put(("approve_downloads", downloads, reply))
                    while not self.cancel.is_set():
                        try:
                            return reply.get(timeout=0.1)
                        except queue.Empty:
                            continue
                    return False

                def setup_progress(*args):
                    self.events.put(("setup_progress", *args))

                media = inspect_export(source, height, start, duration, self.cancel, framing=framing)
                use_second_pass = second_pass and second_pass_available(media[0], media[1], methods[0])
                provision(methods, self.cancel, setup_progress, approve_downloads=approve_downloads,
                          second_pass=use_second_pass, device=device)
                self.events.put(("setup_finished",))
                run_job(source, output, methods, height, start, duration, self.cancel, update,
                        lambda method: self.events.put(("running", method)),
                        lambda result: self.events.put(("result", result)),
                        media=media, quality=quality, second_pass=use_second_pass, device=device)
            except Cancelled:
                end = "Abgebrochen"
            except Exception as exc:
                logger.exception("Export fehlgeschlagen")
                end = str(exc).strip() or "Export fehlgeschlagen."
                protocol = export_log
            finally:
                if handler:
                    logger.removeHandler(handler)
                    handler.close()
                self.events.put(("done", end, protocol))

        threading.Thread(target=work, daemon=True).start()

    def confirm_downloads(self, downloads):
        details = []
        for name, size in downloads:
            if size is None:
                amount = translate("Downloadgröße noch unbekannt")
            else:
                unit = "GiB" if size >= 2**30 else "MiB"
                value = f"{size / (2**30 if unit == 'GiB' else 2**20):.1f}"
                if self.language == "de":
                    value = value.replace(".", ",")
                amount = translate("Bis zu {}").format(f"{value} {unit}")
            details.append(f"• {translate(name)} ({amount})")
        message = (
            translate("Für den gewählten Export werden zusätzliche Dateien benötigt.")
            + "\n\n" + "\n".join(details) + "\n\n"
            + translate("Jetzt herunterladen und einrichten?")
        )
        return messagebox.askyesno(translate("Downloads und Einrichtung"), message,
                                   default=messagebox.NO, parent=self.root)

    def poll(self):
        try:
            while True:
                kind, *data = self.events.get_nowait()
                if kind == "info":
                    path, info, video, token = data
                    if (self.source.get().strip().strip('"') == path
                            and token is self.probe_cancel and not token.is_set()):
                        self.info.set(info)
                        self.source_video = video
                        self.probed_source = path if video is not None else None
                        self.update_second_pass_state()
                elif kind == "approve_downloads":
                    downloads, reply = data
                    self.setup_started = None
                    self.remaining.set("")
                    reply.put(not self.cancel.is_set() and not self.closing and self.confirm_downloads(downloads))
                elif kind == "setup_finished":
                    self.setup_started = None
                    self.remaining.set("")
                elif kind in ("progress", "setup_progress"):
                    if self.cancel.is_set():
                        continue
                    done, total, message, *estimate = data
                    self.status.set(message)
                    if kind == "setup_progress":
                        if self.setup_started is None:
                            self.setup_started = time.monotonic()
                    else:
                        seconds = estimate[0] if estimate else None
                        self.remaining.set(f"Restzeit ca. {format_duration(seconds)}" if seconds is not None else "")
                        if len(estimate) > 1 and self.running_method is not None:
                            self.result_status(self.running_method, estimate[1])
                    if total:
                        self.bar.stop()
                        self.bar.configure(mode="determinate", value=min(100, 100 * done / total))
                    elif self.bar.cget("mode") != "indeterminate":
                        self.bar.configure(mode="indeterminate")
                        self.bar.start(12)
                elif kind == "running":
                    method = data[0]
                    self.running_method = method
                    self.result_status(method, "Wird verarbeitet …")
                    self.results.see(method)
                elif kind == "result":
                    self.running_method = None
                    item = data[0]
                    self.result_details[item.method] = item
                    elapsed = format_duration(item.seconds)
                    self.results.set(item.method, "time", elapsed)
                    if item.output:
                        self.result_labels.pop(item.method, None)
                        self.results.set(item.method, "out", item.output.name)
                    else:
                        self.result_status(item.method, "Fehler · Doppelklick für Details")
                elif kind == "done":
                    self.setup_started = None
                    self.running_method = None
                    message, protocol = data
                    self.bar.stop()
                    self.remaining.set("")
                    if protocol:
                        for method in self.results.get_children():
                            if method not in self.result_details:
                                self.result_details[method] = ModelResult(method, None, 0, message, protocol)
                                self.result_status(method, "Fehler · Doppelklick für Details")
                    elif self.cancel.is_set():
                        for method in self.results.get_children():
                            if method not in self.result_details:
                                self.result_status(method, "Abgebrochen")
                    success = sum(item.output is not None for item in self.result_details.values())
                    self.bar.configure(mode="determinate", value=100 if success else 0)
                    failed = len(self.result_details) - success
                    note = f"{success} fertig, {failed} fehlgeschlagen" if failed else (
                        "Export fertig" if success == 1 else f"{success} Exporte fertig")
                    self.status.set(message.splitlines()[0][:150] if message else note)
                    self.set_busy(False)
                    if self.closing:
                        self.root.destroy()
                        return
                    if success and not failed and not message and not self.cancel.is_set():
                        self.play_ready_sound()
                    if protocol:
                        self.show_export_error("Export", message, protocol)
        except queue.Empty:
            pass
        if self.setup_started is not None and not self.cancel.is_set():
            elapsed = f"Einrichtung seit {format_duration(time.monotonic() - self.setup_started)}"
            if self.remaining.original != elapsed:
                self.remaining.set(elapsed)
        self.root.after(100, self.poll)

    def play_ready_sound(self):
        if sys.platform == "win32":
            try:
                import winsound
                winsound.PlaySound(
                    str(ROOT / "assets" / "ready.wav"),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
                return
            except (ImportError, OSError, RuntimeError):
                pass
        self.root.bell()

    def show_result(self, event):
        item = self.result_details.get(self.results.identify_row(event.y))
        if item and item.error:
            self.show_export_error(METHODS[item.method].name, item.error, item.log or self.export_log)
        elif item and item.output:
            try:
                open_path(item.output)
            except OSError as exc:
                messagebox.showerror(translate("Ausgabe"), str(exc), parent=self.root)

    def show_export_error(self, title, message, protocol):
        message = translate(message)
        if protocol is None or not protocol.is_file():
            messagebox.showerror(title, message, parent=self.root)
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.transient(self.root)
        dialog.configure(background=BG)
        dialog.resizable(False, False)
        content = ttk.Frame(dialog, padding=18)
        content.pack(fill="both")
        ttk.Label(content, text=message, wraplength=480, justify="left").pack(anchor="w")
        actions = ttk.Frame(content)
        actions.pack(fill="x", pady=(14, 0))

        def open_log():
            try:
                open_path(protocol)
            except OSError as exc:
                messagebox.showerror(translate("Protokoll öffnen"), str(exc), parent=dialog)

        ttk.Button(actions, text=translate("Protokoll öffnen"), command=open_log).pack(side="left")
        close = ttk.Button(actions, text=translate("Schließen"), command=dialog.destroy, style="Primary.TButton")
        close.pack(side="right", padx=(10, 0))
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - dialog.winfo_reqheight()) // 2
        dialog.geometry(f"+{max(0, x)}+{max(0, y)}")
        dialog.grab_set()
        close.focus_set()

    def stop(self):
        self.cancel.set()
        self.status.set("Wird abgebrochen …")
        self.remaining.set("")
        self.cancel_button.configure(state="disabled")

    def close(self):
        if self.closing:
            return
        if self.busy and not self.cancel.is_set():
            if not messagebox.askyesno("Scalerina", translate("Laufenden Auftrag abbrechen und Scalerina schließen?"),
                                       parent=self.root):
                return
        self.closing = True
        self.probe_cancel.set()
        if self.crop_preview is not None:
            self.crop_preview.close()
        self.persist()
        if self.busy:
            self.stop()
            self.status.set("Programm wird beendet …")
        else:
            self.root.destroy()


def main():
    # Scope the single-instance lock to this portable installation.
    lock = None
    if os.name == "nt":
        import msvcrt
        folder = APP_DIR / "logs"
        folder.mkdir(exist_ok=True)
        lock = (folder / "application.lock").open("a+b")
        try:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            lock.close()
            from ctypes import windll
            windll.user32.MessageBoxW(None, "Scalerina ist bereits geöffnet.\nScalerina is already open.", "Scalerina", 64)
            return
    try:
        tk_root = tk.Tk()
        App(tk_root)
        tk_root.mainloop()
    except Exception:
        import traceback
        folder = APP_DIR / "logs"
        folder.mkdir(exist_ok=True)
        (folder / "Start.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
