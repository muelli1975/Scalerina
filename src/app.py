"""Scalerina desktop application."""
import ui_standard as ui
import windows_dpi
from dialog_buttons import DialogButton
import download_view
from dataclasses import replace as replace_result
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import font as tkfont
from tkinter import filedialog, ttk
import app_dialogs as messagebox

from completion import CHOICES, Completion
from engine import (APP_DIR, ROOT, Cancelled, DEFAULT_QUALITY, JobError, ModelResult, QUALITY_LEVELS,
                    check_cancel, format_fps, inspect_export, prepare_video, probe, run_job)
from export_control import ExportControl
from export_job import ExportJob, load_paused_job, save_paused_job
from framing import ADJUSTMENTS, ASPECT_CHOICES, Framing, parse_ratio
from crop_preview import CropPreview
from language import ChoiceLabels, DisplayText, LANGUAGES, set_language, static_labels, translate
from preload_models import ModelDownloads, download_amount
from model_hints import ModelHints, pointer_work_area, position_tooltip
from onnx_backends import device_choices
from selection_menu import SelectionMenu
from setup_backend import format_download_size, provision
from theme import (APP_BG as BG, BORDER, GOLD_LIGHT as LIGHT, HOVER_BG, MUTED, PANEL_BG, SECONDARY_BG, TEXT,
                   apply_theme, checkbox, set_control_state)
from titlebar import install_tk_titlebars
from version import VERSION
from workflows import (CPU_DEVICE, GPU_DEVICE, LANCZOS, METHODS,
                       RELATIVE_TARGETS, grouped_methods, methods_for_device, model_name)

DEFAULT_METHOD = "nomos_strong"
VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".m4v", ".avi", ".wmv", ".asf", ".webm",
                    ".m2ts", ".mts", ".mpg", ".mpeg")
DEVICES = device_choices()
HEIGHTS = (*RELATIVE_TARGETS, "480", "720", "1080", "1440", "2160")
SETTINGS = APP_DIR / "settings.json"
RUN_LOG_NAME = re.compile(r"(?:Export|ComfyUI)-(\d{8}-\d{6}-\d{6})\.log")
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
        position_tooltip(window)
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


def format_exact_duration(seconds):
    milliseconds = round(seconds * 1000)
    whole, fraction = divmod(milliseconds, 1000)
    return f"{format_duration(whole)}.{fraction:03d}" if fraction else format_duration(whole)


def prune_run_logs(folder, active_run):
    if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
        return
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


def style_table_headings(tree):
    """Keep Tk's native headings and hit areas, drawing each shared edge once."""
    from tkinter import PhotoImage

    style = ttk.Style(tree)
    element = 'Column.rules'
    if element not in style.element_names():
        # The transparent centre keeps the theme's normal and active cell colours.
        def rules(divider):
            # ttk tiles even the transparent centre. Avoid one draw per pixel.
            width, height = 132, 36
            image = PhotoImage(master=tree, width=width, height=height)
            image.put(BORDER, to=(0, height-2, width, height))
            if divider:
                image.put(BORDER, to=(width-2, 0, width, height))
            return image

        normal, last = rules(True), rules(False)
        tree._root()._heading_rules = normal, last
        # Keep the requested heading size independent of the tile size.
        style.element_create(element, 'image', normal, ('user1', last),
                             width=5, height=5, border=2, padding=2, sticky='nsew')
        layout = style.layout('Treeview.Heading')
        style.layout('Treeview.Heading', [(element if name == 'Treeheading.border' else name, options)
                                          for name, options in layout])
    # Mark the final column without taking over Tk's pointer handling.
    tree.tk.call(tree, 'heading', tree['columns'][-1], 'state', 'user1')


def _post_completion_choices(combo):
    """Tk compares against screen height, which includes the taskbar."""
    y, height = combo.winfo_rooty(), combo.winfo_height()
    _, top, _, bottom = pointer_work_area(
        combo, combo.winfo_rootx() + combo.winfo_width() // 2, y + height // 2)
    reserve = height * len(CHOICES)
    above = y + height + reserve > bottom and y - reserve >= top
    # Keep the width and horizontal shift set by the shared menu fitter.
    style = ttk.Style(combo)
    name = combo.cget("style")
    offsets = combo.tk.splitlist(style.lookup(name, "postoffset") or "0 0 0 0")
    pad = max(0, combo.winfo_screenheight() - y + 1) if above else 0
    if int(offsets[3]) != pad:
        style.configure(name, postoffset=(*map(int, offsets[:3]), pad))


class App:
    def __init__(self, root):
        self.root = root
        windows_dpi.sync_dpi(root)
        ui.install(root, compact=True, starts=("Primary.TButton",), stops=("Danger.TButton",))
        if os.name == "nt":
            root.iconbitmap(default=str(ROOT / "assets" / "scalerina.ico"))
        elif root.tk.call("tk", "windowingsystem") == "x11":
            from PIL import Image, ImageTk
            with Image.open(ROOT / "assets/scalerina.ico") as source:
                self.program_icon = ImageTk.PhotoImage(source, master=root)
            root.iconphoto(True, self.program_icon)
        self.events = queue.Queue()
        self.cancel = ExportControl(lambda state: self.events.put((state,)))
        self.job = None
        self.paused = False
        self.pause_ready = False
        self.pause_pending = False
        self.keep_saved_job = False
        self.resume_file = SETTINGS.with_name("paused-export.json")
        try:
            self.saved_job = load_paused_job(self.resume_file)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
            logging.getLogger("scalerina").warning("Saved export could not be read: %s", exc)
            self.saved_job = None
        self.probe_cancel = threading.Event()
        self.source_video = None
        self.probed_source = None
        self.crop_rect = None
        self.crop_preview = None
        self.busy = False
        self.running_method = None
        self.closing = False
        self.log_folder = APP_DIR / "logs"
        if not self.resume_file.exists():
            from log_retention import expire_logs
            expire_logs(self.log_folder)
        self.export_log = None
        self.batch_progress = None
        self.export_fraction = 0.0
        self.preloads = ModelDownloads(self)
        self.finish_after_downloads = False
        self.completion = Completion(self)
        self.settings = load_settings()
        self.language = set_language(self.settings.get("language"))
        self.source = tk.StringVar()
        self.output = tk.StringVar(value=self.settings.get("output", ""))
        saved_device = self.settings.get("device", DEVICES[0])
        self.device = tk.StringVar(value=saved_device if saved_device in DEVICES else DEVICES[0])
        self.method = tk.StringVar(value=self.settings.get("method", DEFAULT_METHOD))
        self.method_display = tk.StringVar()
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
        self.full = tk.BooleanVar(value=True)
        self.aspect = tk.StringVar(value=ASPECT_CHOICES[0])
        self.custom_aspect = tk.StringVar(value="")
        self.adjustment = tk.StringVar(value=ADJUSTMENTS[0])
        self.info = DisplayText(value="")
        saved_status = "Bereit"
        if self.saved_job:
            saved_status = ("Ein Auftrag ist gespeichert." if self.saved_job[0].method in METHODS
                            else "Das gespeicherte Verfahren ist nicht verfügbar.")
        self.status = DisplayText(value=saved_status)
        self.remaining = DisplayText(value="")
        self.controls = []
        self.layout_scale = root.winfo_fpixels("1i") / 96
        self.compact_layout = root.winfo_screenheight() < self.layout_px(690)
        style = apply_theme(root)
        style.configure("Muted.TLabel", foreground=MUTED)
        if sys.platform == 'win32':
            windows_dpi.scale_theme(self, style)
        self.build()
        if sys.platform == 'win32':
            windows_dpi.fit_choices(self)
        self.static_labels = static_labels(self.root)
        self.refresh_language()
        self.source.trace_add("write", self.source_changed)
        self.device.trace_add("write", self.update_methods)
        self.method.trace_add("write", self.method_changed)
        self.aspect.trace_add("write", self.aspect_changed)
        self.custom_aspect.trace_add("write", self.aspect_changed)
        self.adjustment.trace_add("write", self.refresh_framing)
        self.refresh_framing()
        self.cut_state()
        for field in (*self.controls, self.completion_selector):
            if isinstance(field, ttk.Entry):
                field.configure(exportselection=False)
                field.bind("<FocusOut>", self.clear_selection, add="+")
            if isinstance(field, ttk.Combobox):
                field.bind("<<ComboboxSelected>>", self.clear_selection, add="+")
        root.bind("<Button-1>", self.leave_field_on_click, add="+")
        root.update_idletasks()
        min_width, min_height = root.winfo_reqwidth(), root.winfo_reqheight()
        root.minsize(min_width, min_height)
        width = min(self.layout_px(860), root.winfo_screenwidth() - self.layout_px(32))
        height = min(self.layout_px(640), root.winfo_screenheight() - self.layout_px(72))
        root.geometry(f"{max(width, min_width)}x{max(height, min_height)}")
        ui.fit_window(root, max(width, min_width), max(height, min_height),
                      (min_width, min_height))
        install_tk_titlebars(root)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.update_pause_button()
        root.after(100, self.poll)

    def layout_px(self, pixels):
        return round(pixels * self.layout_scale)

    def build(self):
        gap = self.layout_px(8)
        row_pad = self.layout_px(3)
        button_gap = self.layout_px(5)
        body = ttk.Frame(self.root, padding=self.layout_px(10))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)

        top = ttk.Frame(body)
        top.grid(row=0, column=0, sticky="ew", pady=(0, self.layout_px(4)))
        ttk.Label(top, text="Scalerina", foreground=LIGHT,
                  font=ui.heading_font(self.root)).pack(side="left")

        ttk.Label(top, text="Videos hochskalieren", style="Muted.TLabel",
                  font=ui.heading_font(self.root, subtitle=True)).pack(
            side="left", padx=self.layout_px(12), pady=(self.layout_px(8), 0))

        self.language_name = tk.StringVar(value=LANGUAGES[self.language])
        selector = ttk.Combobox(top, textvariable=self.language_name, values=tuple(LANGUAGES.values()),
                                width=10, state="readonly")
        selector.pack(side="right")
        selector.bind("<<ComboboxSelected>>", self.change_language)
        self.controls.append(selector)

        form = ttk.Frame(body)
        form.grid(row=1, column=0, sticky="ew")
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Quelle").grid(row=0, column=0, sticky="e", padx=(0, gap))
        source_entry = ttk.Entry(form, textvariable=self.source)
        source_entry.grid(row=0, column=1, sticky="ew", padx=(0, gap))
        source_entry.bind("<Return>", self.inspect)
        source_entry.bind("<FocusOut>", self.inspect)
        source_buttons = ttk.Frame(form)
        source_buttons.grid(row=0, column=2, sticky="w")
        file_button = ttk.Button(source_buttons, text="Datei …", command=self.pick_source)
        folder_button = ttk.Button(source_buttons, text="Ordner …", command=self.pick_folder)
        file_button.pack(side="left")
        folder_button.pack(side="left", padx=(button_gap, 0))
        self.controls += [source_entry, file_button, folder_button]
        self.source_info_label = ttk.Label(form, textvariable=self.info, style="Muted.TLabel",
                                           width=1, anchor="w", justify="left")
        self.source_info_label.grid(row=1, column=1, columnspan=2, sticky="ew",
                                    pady=row_pad)
        self.source_info_label.bind("<Configure>", self.wrap_label)
        ttk.Label(form, text="Ausgabeordner").grid(row=2, column=0, sticky="e", padx=(0, gap))
        output = ttk.Entry(form, textvariable=self.output)
        output.grid(row=2, column=1, sticky="ew", padx=(0, gap))
        output_button = ttk.Button(form, text="Auswählen …", command=self.pick_output)
        output_button.grid(row=2, column=2, sticky="w")
        self.controls += [output, output_button]

        processing = ttk.Frame(form)
        processing.grid(row=3, column=1, columnspan=2, sticky="w", pady=(gap, row_pad))
        ttk.Label(processing, text="Verfahren").grid(row=0, column=0, sticky="w")
        ttk.Label(processing, text="Gerät").grid(row=0, column=1, sticky="w")
        font = tkfont.nametofont("TkDefaultFont", root=self.root)
        widest_model = max(font.measure(method.name) for method in METHODS.values())
        digit_width = font.measure("0")
        method_width = (widest_model + digit_width - 1) // digit_width
        self.method_button = ttk.Menubutton(processing, textvariable=self.method_display, width=method_width)
        self.model_hints = ModelHints(self.method_button, self.method.get, lambda: self.language)
        self.method_menu = SelectionMenu(self.method_button, self.method, tearoff=False,
                                         background=SECONDARY_BG, foreground=TEXT, activeforeground=BG,
                                         activebackground=LIGHT, disabledforeground=LIGHT,
                                         borderwidth=1, relief="flat", activeborderwidth=0)
        self.method_button.configure(menu=self.method_menu, takefocus="ttk::takefocus")
        self.model_hints.bind_menu(self.method_menu)
        self.method_button.grid(row=1, column=0, sticky="w", padx=(0, gap))
        device = ttk.Combobox(processing, textvariable=self.device, values=DEVICES, state="readonly", width=9)
        device.grid(row=1, column=1, sticky="nsw")
        self.download_button = ttk.Button(processing, text="Modelle vorab laden …", command=self.preloads.open)
        self.download_button.grid(row=1, column=2, sticky="w", padx=(gap, 0))
        self.device_tip = Tooltip(device, "CPU verarbeitet und kodiert das Video ohne Grafikkarte.")
        self.controls += [self.method_button, device]

        output_options = ttk.Frame(form)
        output_options.grid(row=4, column=1, columnspan=2, sticky="w", pady=row_pad)
        ttk.Label(output_options, text="Zielgröße").grid(row=0, column=0, sticky="w")
        ttk.Label(output_options, text="Videoqualität").grid(row=0, column=1, sticky="w")
        size = ttk.Frame(output_options)
        size.grid(row=1, column=0, sticky="w", padx=(0, gap))
        height = ttk.Combobox(size, textvariable=self.height, values=HEIGHTS, state="readonly", width=7)
        height.pack(side="left")
        self.height_unit = tk.StringVar(value="px")
        ttk.Label(size, textvariable=self.height_unit, width=2).pack(side="left", padx=(row_pad, 0))
        self.height.trace_add("write", self.update_height_unit)
        self.update_height_unit()
        quality_row = ttk.Frame(output_options)
        quality_row.grid(row=1, column=1, sticky="w")
        quality = ttk.Combobox(quality_row, textvariable=self.quality, values=tuple(QUALITY_LEVELS),
                               state="readonly", width=12)
        quality.pack(side="left")
        ttk.Label(quality_row, text="MP4 · H.264", style="Muted.TLabel").pack(side="left", padx=(row_pad, 0))
        self.controls += [height, quality]

        ttk.Label(form, text="Seitenverhältnis").grid(row=5, column=0, sticky="e", padx=(0, gap), pady=row_pad)
        self.aspect_row = ttk.Frame(form)
        self.aspect_row.grid(row=5, column=1, columnspan=2, sticky="w", pady=row_pad)
        self.aspect_combo = ttk.Combobox(self.aspect_row, textvariable=self.aspect,
                                         values=ASPECT_CHOICES, state="readonly", width=20)
        self.aspect_combo.pack(side="left")
        self.custom_aspect_entry = ttk.Entry(self.aspect_row, textvariable=self.custom_aspect, width=9)
        self.adjust_combo = ttk.Combobox(self.aspect_row, textvariable=self.adjustment,
                                         values=ADJUSTMENTS, state="readonly", width=12)
        self.adjust_combo.pack(side="left", padx=(gap, 0))
        self.choices = (ChoiceLabels(quality, self.quality, QUALITY_LEVELS),
                        ChoiceLabels(self.aspect_combo, self.aspect, ASPECT_CHOICES),
                        ChoiceLabels(self.adjust_combo, self.adjustment, ADJUSTMENTS))
        self.crop_button = ttk.Button(self.aspect_row, text="Ausschnitt wählen …", command=self.choose_crop)
        self.crop_button.pack(side="left", padx=(gap, 0))
        self.aspect_tip = Tooltip(self.aspect_combo,
            "Automatisch berücksichtigt das in der Datei hinterlegte Seitenverhältnis. "
            "Eine feste Vorgabe kann falsche Bildproportionen korrigieren oder einen Beschnitt bestimmen.")
        self.adjust_tip = Tooltip(self.adjust_combo, ADJUSTMENT_TIP)
        self.controls += [self.aspect_combo, self.custom_aspect_entry, self.adjust_combo, self.crop_button]

        ttk.Label(form, text="Testausschnitt").grid(row=6, column=0, sticky="e", padx=(0, gap), pady=row_pad)
        cut = ttk.Frame(form)
        cut.grid(row=6, column=1, columnspan=2, sticky="w", pady=row_pad)
        self.full_box = checkbox(cut, "Ganzes Video", variable=self.full, command=self.cut_state)
        self.full_box.pack(side="left", padx=(0, gap))
        ttk.Label(cut, text="Start").pack(side="left", padx=(0, button_gap))
        self.start_entry = ttk.Entry(cut, textvariable=self.start, width=11)
        self.start_entry.pack(side="left", padx=(0, gap))
        ttk.Label(cut, text="Länge").pack(side="left", padx=(0, button_gap))
        self.length_entry = ttk.Entry(cut, textvariable=self.length, width=11)
        self.length_entry.pack(side="left")
        self.controls += [self.full_box, self.start_entry, self.length_entry]

        self.results = ttk.Treeview(body, columns=("model", "time", "out"), show="headings",
                                    height=2 if self.compact_layout else 3)
        style_table_headings(self.results)
        self.results.tag_configure('odd', background=SECONDARY_BG)
        self.results.tag_configure('even', background=HOVER_BG)
        self.results.heading("model", text="Verfahren")
        self.results.heading("time", text="Rechenzeit")
        self.results.heading("out", text="Ausgabe")
        self.results.column("model", width=self.layout_px(286), minwidth=self.layout_px(202), stretch=False)
        self.results.column("time", width=self.layout_px(112), anchor="center", stretch=False)
        self.results.column("out", width=self.layout_px(288), minwidth=self.layout_px(190))
        self.results.grid(row=2, column=0, sticky="nsew", pady=(gap, 0))
        self.results.bind("<Double-1>", self.show_result)
        self.results.bind("<FocusOut>", self.clear_result_selection, add="+")
        self.result_details = {}
        self.result_labels = {}

        export = ttk.Frame(body)
        export.grid(row=3, column=0, sticky="ew", pady=(self.layout_px(6), 0))
        export.columnconfigure(0, weight=1)
        status = ttk.Frame(export)
        status.grid(row=0, column=0, sticky="ew", pady=(0, row_pad))
        status.columnconfigure(0, weight=1)
        status.rowconfigure(0, minsize=2 * tkfont.nametofont("TkDefaultFont", root=self.root).metrics("linespace"))
        self.status_label = ttk.Label(status, textvariable=self.status, width=1, anchor="w", justify="left")
        self.status_label.grid(row=0, column=0, sticky="new", padx=(0, gap))
        self.status_label.bind("<Configure>", self.wrap_label)
        ttk.Label(status, textvariable=self.remaining, style="Muted.TLabel").grid(row=0, column=1, sticky="ne")
        self.bar = ttk.Progressbar(export, mode="determinate", maximum=100)
        self.bar.grid(row=1, column=0, sticky="ew")

        footer = ttk.Frame(export)
        footer.grid(row=2, column=0, sticky="ew", pady=(gap, 0))
        ttk.Label(footer, text="Nach dem Export").pack(side="left", padx=(0, gap))
        self.completion_selector = ttk.Combobox(footer, state="readonly", width=25)
        if sys.platform == "win32":
            self.completion_selector.configure(
                style="Completion.TCombobox",
                postcommand=lambda: _post_completion_choices(self.completion_selector))
        self.completion_selector.pack(side="left")
        self.choices += (ChoiceLabels(self.completion_selector, self.completion.choice, CHOICES),)
        actions = ttk.Frame(footer)
        actions.pack(side="right")
        self.pause_button = ttk.Button(actions, text="Pausieren", command=self.toggle_pause, state="disabled")
        self.pause_button.pack(side="left", padx=(0, button_gap))
        self.cancel_button = ttk.Button(actions, text="Abbrechen", command=self.stop, state="disabled",
                                        style="Danger.TButton")
        self.cancel_button.pack(side="left", padx=(0, button_gap))
        self.export_button = ttk.Button(actions, text="Start", command=self.start_export, style="Primary.TButton")
        self.export_button.pack(side="left")

    def change_language(self, _event=None):
        code = next(code for code, label in LANGUAGES.items() if label == self.language_name.get())
        self.language = set_language(code)
        self.refresh_language()
        self.persist()

    def refresh_language(self):
        self.root.title(f"Scalerina – {VERSION}")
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
        self.update_methods()
        self.preloads.localize()
        self.update_download_controls()
        self.model_hints.hide()
        for tip in (self.device_tip, self.aspect_tip, self.adjust_tip):
            tip.hide()
        if self.crop_preview is not None:
            self.crop_preview.refresh_language()
        self.update_pause_button()

    def result_status(self, item, text):
        self.result_labels[item] = text
        self.results.set(item, "out", translate(text))

    def update_height_unit(self, *_):
        self.height_unit.set("" if self.height.get() in RELATIVE_TARGETS else "px")

    def source_changed(self, *_):
        self.probe_cancel.set()
        self.source_video = self.probed_source = None
        if self.crop_preview is not None:
            self.crop_preview.close()
        self.crop_rect = None
        self.aspect.set(ASPECT_CHOICES[0])
        self.custom_aspect.set("")
        self.adjustment.set(ADJUSTMENTS[0])
        self.info.set("Ordnerstapel · Alle Videos im Ordner" if self.source_is_folder() else "")
        self.cut_state()
        self.refresh_framing()

    def aspect_changed(self, *_):
        self.crop_rect = None
        self.refresh_framing()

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
            self.custom_aspect_entry.pack(side="left", padx=(self.layout_px(8), 0), before=self.adjust_combo)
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
            self.refresh_framing()

        self.crop_preview = CropPreview(self.root, source, self.source_video, framing, start, duration,
            apply_crop, lambda: setattr(self, "crop_preview", None), parse_duration, format_duration)

    def refresh_framing(self, *_):
        self.update_framing_controls()
        if (self.source_video is not None
                and self.probed_source == self.source.get().strip().strip('"')):
            video = self.source_video
            try:
                video = prepare_video(self.source_video, self.current_framing())
            except (ValueError, JobError):
                pass
            self.update_source_info(self.source_video, video)

    def update_methods(self, *_):
        selected = self.method.get()
        device = self.device.get()
        available = set(methods_for_device(device))
        if selected not in available:
            selected = next((method for method in available if selected in
                             (METHODS[method].name, model_name(method, GPU_DEVICE))), DEFAULT_METHOD)
        self.method_menu.clear_entries()
        self.method_menu.add_choice(METHODS[LANCZOS].name, LANCZOS, self.method_changed)
        self.method_menu.add_separator()
        for category, keys in grouped_methods(available):
            self.method_menu.add_heading(translate(category))
            for method in keys:
                self.method_menu.add_choice(METHODS[method].name, method, self.method_changed)
        self.method.set(selected)
        self.method_display.set(METHODS[selected].name)
        self.method_menu.update_marks()

    def method_changed(self, *_):
        self.update_download_controls()
        self.model_hints.hide()
        self.method_display.set(METHODS[self.method.get()].name)

    def persist(self):
        data = {
            "output": self.output.get().strip(), "method": self.method.get(), "height": self.height.get(),
            "device": self.device.get(), "language": self.language,
            "quality": QUALITY_LEVELS[self.quality.get()],
            "input_folder": self.settings.get("input_folder", ""),
        }
        temp = SETTINGS.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(SETTINGS)
        except OSError:
            self.status.set("Einstellungen konnten nicht gespeichert werden.")
            return False
        return True

    def pick_source(self):
        value = filedialog.askopenfilename(
            parent=self.root, title=translate("Videodatei öffnen"),
            initialdir=self.settings.get("input_folder") or str(Path.home()),
            filetypes=[("Videos", " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)), (translate("Alle Dateien"), "*.*")],
        )
        if value:
            self.source.set(value)
            self.settings["input_folder"] = str(Path(value).parent)
            self.inspect()

    def pick_folder(self):
        value = filedialog.askdirectory(
            parent=self.root, title=translate("Videoordner wählen"),
            initialdir=self.settings.get("input_folder") or str(Path.home()), mustexist=True,
        )
        if value:
            self.settings["input_folder"] = value
            self.source.set(value)

    def source_is_folder(self):
        value = self.source.get().strip().strip('"')
        return bool(value) and Path(value).expanduser().is_dir()

    def pick_output(self):
        value = filedialog.askdirectory(parent=self.root, title=translate("Ausgabeordner wählen"),
                                        initialdir=self.output.get() or self.settings.get("input_folder") or str(Path.home()))
        if value:
            self.output.set(value)

    def methods(self):
        return (self.method.get(),)

    def clear_selection(self, event):
        event.widget.selection_clear()

    def clear_result_selection(self, _event=None):
        self.results.selection_remove(*self.results.selection())
        self.results.focus("")

    def leave_field_on_click(self, event):
        target = event.widget
        if not isinstance(target, tk.Misc) or target.winfo_toplevel() is not self.root:
            return
        if target is not self.results or not self.results.identify_row(event.y):
            self.clear_result_selection()
            if self.root.focus_get() is self.results:
                self.root.focus_set()
        focused = self.root.focus_get()
        if isinstance(focused, ttk.Entry) and not isinstance(target, ttk.Entry):
            self.root.focus_set()

    def inspect(self, _event=None):
        value = self.source.get().strip().strip('"')
        if self.busy or not value or self.source_is_folder():
            return
        self.probe_cancel.set()
        local_cancel = self.probe_cancel = threading.Event()
        self.info.set("Video wird geprüft …")

        def work():
            data = None
            try:
                data = probe(Path(value).expanduser(), local_cancel, check_timing=True)
                message = ""
            except (OSError, ValueError, JobError) as exc:
                message = str(exc).splitlines()[0]
            except Cancelled:
                return
            if not local_cancel.is_set():
                self.events.put(("info", value, message, data, local_cancel))
        threading.Thread(target=work, daemon=True).start()

    def wrap_label(self, event):
        width = max(1, event.width - 4)
        if str(event.widget.cget("wraplength")) != str(width):
            event.widget.configure(wraplength=width)

    def update_source_info(self, source, prepared):
        size = f"{source.width} × {source.height}"
        if (prepared.width, prepared.height) != (source.width, source.height):
            label = "Ausschnitt" if prepared.geometry.crop else "Angepasst"
            size += f" · {label} {prepared.width} × {prepared.height}"
        duration = f" · {format_duration(source.duration)}" if source.duration is not None else ""
        flags = " · HDR" if source.hdr else " · Halbbilder" if source.interlaced else ""
        timing = " · Variable Bildrate → Export mit konstanter Bildrate" if source.variable_fps else ""
        self.info.set(f"{size} · {float(source.fps):.3f} fps{duration}{flags}{timing}")

    def cut_state(self):
        folder = self.source_is_folder()
        state = "disabled" if self.busy or self.full.get() or folder else "normal"
        set_control_state(self.full_box, "disabled" if self.busy or folder else "normal")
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
        self.refresh_framing()
        self.update_download_controls()
        self.cancel_button.configure(text=translate("Abbrechen"), state="normal" if active else "disabled")
        self.update_pause_button()

    def update_download_controls(self):
        self.download_button.configure(text=translate("Modelldownloads …" if self.preloads.window is not None
                                                      else "Modelle vorab laden …"))
        self.export_button.configure(state="disabled" if self.busy or self.closing or
                                     self.preloads.conflicts(self.method.get()) else "normal")
        self.update_pause_button()

    def update_pause_button(self):
        resume = self.paused if self.busy else bool(self.saved_job and self.saved_job[0].method in METHODS)
        available = ((self.pause_ready or self.paused) and not self.pause_pending and not self.cancel.is_set()
                     if self.busy else resume)
        if not self.busy and self.saved_job and self.preloads.conflicts(self.saved_job[0].method):
            available = False
        available = available and not self.closing
        self.pause_button.configure(text=translate("Fortsetzen" if resume else "Pausieren"),
                                    state="normal" if available else "disabled")

    def toggle_pause(self):
        if not self.busy:
            if self.saved_job:
                self.resume_export()
        elif (self.pause_ready or self.paused) and not self.pause_pending and not self.cancel.is_set():
            self.pause_pending = True
            if self.paused:
                self.cancel.resume()
            else:
                self.cancel.pause()
                self.status.set("Pausieren wird vorbereitet …")
            self.update_pause_button()

    def forget_paused_job(self):
        if self.saved_job:
            self.saved_job[0].remove_parts()
        self.resume_file.unlink(missing_ok=True)
        self.saved_job = None

    def resume_export(self):
        job, previous_results = self.saved_job
        if self.closing or self.preloads.conflicts(job.method):
            return
        if (job.device not in DEVICES or job.method not in methods_for_device(job.device)
                or job.quality not in QUALITY_LEVELS.values() or str(job.height) not in HEIGHTS):
            messagebox.showerror("Scalerina", translate("Das gespeicherte Verfahren ist nicht verfügbar."),
                                 parent=self.root)
            return
        self.source.set(str(job.source))
        self.output.set(job.output_setting)
        self.device.set(job.device)
        self.method.set(job.method)
        self.height.set(str(job.height))
        self.quality.set(next(label for label, quality in QUALITY_LEVELS.items() if quality == job.quality))
        self.full.set(job.duration is None)
        self.start.set(format_exact_duration(job.start))
        if job.duration is not None:
            self.length.set(format_exact_duration(job.duration))
        self.adjustment.set(job.framing.mode)
        if job.framing.ratio is not None:
            ratio = job.framing.ratio
            standard = f"{ratio.numerator}:{ratio.denominator}"
            self.aspect.set(standard if standard in ASPECT_CHOICES else ASPECT_CHOICES[-1])
            if self.aspect.get() == ASPECT_CHOICES[-1]:
                self.custom_aspect.set(standard)
        self.crop_rect = job.framing.crop
        self.inspect()
        self.start_job(job, previous_results)

    def start_export(self):
        if self.busy or self.closing or self.preloads.conflicts(self.method.get()):
            return
        value = self.source.get().strip().strip('"')
        try:
            source = Path(value).expanduser().resolve()
            batch = bool(value) and source.is_dir()
            if batch:
                sources = tuple(sorted(
                    (path for path in source.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file()),
                    key=lambda path: (path.name.casefold(), path.name),
                ))
                if not sources:
                    raise JobError("Der Ordner enthält keine unterstützten Videos.")
            elif value and source.is_file():
                sources = (source,)
            else:
                raise JobError("Bitte eine vorhandene Videodatei oder einen Ordner auswählen.")
            full = batch or self.full.get()
            start = 0.0 if full else parse_duration(self.start.get())
            duration = None if full else parse_duration(self.length.get())
            if duration is not None and duration <= 0:
                raise ValueError
            height = self.height.get()
            if height not in RELATIVE_TARGETS:
                height = int(height)
            quality = QUALITY_LEVELS.get(self.quality.get())
            if quality is None:
                raise JobError("Bitte eine gültige Videoqualität auswählen.")
            methods = self.methods()
            device = self.device.get()
            framing = self.current_framing()
            dest = self.output.get().strip().strip('"')
            output = Path(dest).expanduser().resolve() if dest else (source if batch else source.parent) / "output"
        except (ValueError, OverflowError):
            messagebox.showerror(translate("Testausschnitt"), translate("Bitte Zeiten im Format HH:MM:SS und eine Länge größer als 00:00:00 eingeben."), parent=self.root)
            return
        except (JobError, OSError) as exc:
            messagebox.showerror("Export", translate(str(exc)), parent=self.root)
            return
        if self.saved_job:
            if not messagebox.askyesno("Scalerina", translate("Gespeicherten Auftrag verwerfen und neu starten?"),
                                       parent=self.root, language=self.language, action=('Verwerfen und neu starten', 'Discard and restart')):
                return
            try:
                self.forget_paused_job()
            except OSError as exc:
                messagebox.showerror("Scalerina", str(exc), parent=self.root)
                return
        job = ExportJob(source, sources, batch, output, height, start, duration, methods[0], device,
                        quality, framing, dest)
        self.start_job(job, {})

    def start_job(self, job, previous_results):
        self.job = job
        self.finish_after_downloads = False
        self.keep_saved_job = False
        self.cancel.reset_for_job()
        self.paused = self.pause_ready = self.pause_pending = False
        self.persist()
        self.set_busy(True)
        self.status.set("Export wird vorbereitet …")
        self.remaining.set("")
        self.results.delete(*self.results.get_children())
        self.result_details.clear()
        self.result_labels.clear()
        self.batch_progress = None
        self.export_fraction = 0.0
        self.bar.configure(mode="indeterminate")
        self.bar.start(12)
        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        export_log = self.export_log = self.log_folder / f"Export-{name}.log"
        methods = (job.method,)
        for item_id, entry in previous_results.items():
            self.events.put(("running", item_id, model_name(job.method, job.device),
                             job.sources[int(item_id) - 1].name, int(item_id) if job.batch else None,
                             len(job.sources)))
            self.events.put(("result", item_id, entry))

        def work():
            logger = logging.getLogger("scalerina")
            logger.setLevel(logging.DEBUG)
            handler = None
            end = ""
            protocol = None
            try:
                self.log_folder.mkdir(exist_ok=True)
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
                    return self.ask_downloads(downloads, self.cancel)

                def setup_progress(*args):
                    self.events.put(("setup_progress", *args))

                completed = dict(previous_results)
                save_paused_job(self.resume_file, job, completed)
                provisioned = False
                method, = methods
                for index, path in enumerate(job.sources, start=1):
                    check_cancel(self.cancel)
                    item_id = str(index)
                    if item_id in previous_results:
                        continue
                    self.events.put(("running", item_id, model_name(method, job.device), path.name,
                                     index if job.batch else None, len(job.sources)))
                    logger.info("Datei %d/%d · %s", index, len(job.sources), path)
                    try:
                        update(None, None, "Quelldatei wird geprüft …", None, "Quelldatei wird geprüft …")
                        media = inspect_export(path, job.height, job.start, job.duration, self.cancel, framing=job.framing)
                    except (JobError, OSError, ValueError) as exc:
                        if not job.batch:
                            raise
                        logger.exception("Datei konnte nicht vorbereitet werden")
                        self.events.put(("result", item_id, ModelResult(method, None, 0, str(exc), export_log)))
                        continue
                    # Setup errors stop the job. File-specific export errors are reported and the batch continues.
                    if not provisioned:
                        self.events.put(("pause_ready", False))
                        check_cancel(self.cancel)
                        provision(methods, self.cancel, setup_progress, approve_downloads=approve_downloads,
                                  device=job.device)
                        provisioned = True
                    self.events.put(("pause_ready", True))

                    def result(entry):
                        entry = replace_result(entry, log=export_log)
                        self.events.put(("result", item_id, entry))
                        if entry.output:
                            completed[item_id] = entry
                            try:
                                save_paused_job(self.resume_file, job, completed)
                            except OSError as exc:
                                raise RuntimeError("Auftragsstand konnte nicht aktualisiert werden.") from exc
                            parts = job.checkpoint_dir / item_id
                            try:
                                if parts.is_dir():
                                    shutil.rmtree(parts)
                            except OSError:
                                logger.warning("Videoabschnitte konnten nicht entfernt werden: %s", parts, exc_info=True)

                    try:
                        run_job(path, job.output, methods, job.height, job.start, job.duration,
                                self.cancel, update, lambda _method: None, result, media=media,
                                quality=job.quality, device=job.device,
                                checkpoint=job.checkpoint_dir / item_id)
                    except (JobError, OSError, ValueError) as exc:
                        if not job.batch:
                            raise
                        logger.exception("Datei konnte nicht exportiert werden")
                        result(ModelResult(method, None, 0, str(exc)))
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

    def ask_downloads(self, downloads, cancel, *, preloading=False):
        reply = queue.Queue(maxsize=1)
        self.events.put(("preload_approve" if preloading else "approve_downloads", downloads, reply, cancel))
        while not cancel.is_set():
            try:
                return reply.get(timeout=0.1)
            except queue.Empty:
                pass
        return False

    def confirm_downloads(self, downloads):
        rows = [(translate(name), size) for name, size in dict(downloads).items()]
        return download_view.confirm(self.root, rows, self.language)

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
                        self.refresh_framing()
                elif kind == "approve_downloads":
                    downloads, reply, token = data
                    reply.put(not token.is_set() and not self.closing and self.confirm_downloads(downloads))
                elif kind == "preload_approve":
                    downloads, reply, token = data
                    if not token.is_set() and not self.closing:
                        self.preloads.ask(downloads, reply)
                elif kind == "preload_progress":
                    if not self.preloads.cancel.is_set():
                        self.preloads.progress(*data)
                elif kind == "preload_stage_done":
                    self.preloads.stage_done(*data)
                elif kind == "pause_ready":
                    self.pause_ready = data[0]
                    self.update_pause_button()
                elif kind in ("paused", "resumed", "pause_failed"):
                    if self.cancel.is_set():
                        continue
                    self.paused, self.pause_pending = kind == "paused", False
                    if self.paused:
                        self.bar.stop()
                        self.status.set("Export pausiert")
                        if self.running_method is not None:
                            self.result_status(self.running_method, "Export pausiert")
                    elif kind == "pause_failed":
                        self.status.set("Der Export konnte nicht pausiert werden.")
                    else:
                        self.status.set("Export wird fortgesetzt …")
                        if self.running_method is not None:
                            self.result_status(self.running_method, "Export wird fortgesetzt …")
                    if not self.paused and self.bar.cget("mode") == "indeterminate":
                        self.bar.start(12)
                    self.remaining.set("")
                    self.update_pause_button()
                elif kind in ("progress", "setup_progress"):
                    if self.closing and self.keep_saved_job:
                        if not self.cancel.is_set() and len(data) > 4 and data[4]:
                            self.status.set("Auftrag wird gesichert … · " + data[4])
                        continue
                    if self.cancel.is_set() or self.paused:
                        continue
                    done, total, message, *estimate = data
                    if self.batch_progress:
                        index, count = self.batch_progress
                        message = f"Video {index} von {count} · {message}"
                    self.status.set(message)
                    if kind == "setup_progress":
                        if self.running_method is not None:
                            self.result_status(self.running_method, "Einrichtung läuft …")
                    else:
                        seconds = estimate[0] if estimate else None
                        self.remaining.set(f"Noch ca. {format_duration(max(1, seconds))}" if seconds is not None else "")
                        if self.running_method is not None:
                            self.result_status(self.running_method,
                                               estimate[1] if len(estimate) > 1 else "Wird verarbeitet …")
                    if total:
                        self.bar.stop()
                        fraction = min(1, done / total)
                        if kind == "progress" and self.batch_progress:
                            index, count = self.batch_progress
                            fraction = (index - 1 + fraction) / count
                        if kind == "progress":
                            self.export_fraction = max(self.export_fraction, fraction)
                            fraction = self.export_fraction
                        self.bar.configure(mode="determinate", value=100 * fraction)
                    elif self.bar.cget("mode") != "indeterminate":
                        self.bar.configure(mode="indeterminate")
                        self.bar.start(12)
                elif kind == "running":
                    item_id, model, source, index, count = data
                    self.running_method = item_id
                    self.batch_progress = (index, count) if index is not None else None
                    caption = f"{source} · {model}" if self.batch_progress else model
                    self.results.insert("", "end", iid=item_id, values=(caption, "–", ""))
                    tag = 'even' if self.results.index(item_id) % 2 else 'odd'
                    self.results.item(item_id, tags=(tag,))
                    self.result_status(item_id, "Wird verarbeitet …")
                    self.results.see(item_id)
                elif kind == "result":
                    self.running_method = None
                    self.remaining.set("")
                    item_id, item = data
                    self.result_details[item_id] = item
                    self.results.set(item_id, "time", format_duration(item.seconds))
                    if item.output:
                        self.result_labels.pop(item_id, None)
                        self.results.set(item_id, "out", item.output.name)
                    else:
                        self.result_status(item_id, "Fehler · Doppelklick für Details")
                elif kind == "shutdown_result":
                    if self.completion.completed_shutdown(data[0]):
                        return
                elif kind == "done":
                    self.running_method = None
                    self.batch_progress = None
                    message, protocol = data
                    self.bar.stop()
                    self.remaining.set("")
                    if protocol:
                        for item_id in self.results.get_children():
                            if item_id not in self.result_details:
                                self.result_details[item_id] = ModelResult(self.method.get(), None, 0, message, protocol)
                                self.result_status(item_id, "Fehler · Doppelklick für Details")
                    elif self.cancel.is_set():
                        for method in self.results.get_children():
                            if method not in self.result_details:
                                self.result_status(method, "Abgebrochen")
                    success = sum(item.output is not None for item in self.result_details.values())
                    finished = not message and not self.cancel.is_set()
                    self.bar.configure(mode="determinate", value=(100 if success else 0) if finished
                                       else 100 * self.export_fraction)
                    failed = len(self.result_details) - success
                    note = f"{success} fertig, {failed} fehlgeschlagen" if failed else (
                        "Export fertig" if success == 1 else f"{success} Exporte fertig")
                    if success == 1 and not failed and finished:
                        result, = self.result_details.values()
                        if result.fps is not None:
                            note += f" · {format_fps(result.fps)}"
                    self.status.set(message.splitlines()[0][:150] if message else note)
                    self.paused = self.pause_ready = self.pause_pending = False
                    if self.job is not None and not self.keep_saved_job:
                        try:
                            parts = self.job.checkpoint_dir
                            pending_parts = parts.is_dir() and any(parts.iterdir())
                            retryable = protocol or (failed and (pending_parts or self.saved_job))
                            if retryable and not self.cancel.is_set():
                                completed = {key: item for key, item in self.result_details.items() if item.output}
                                save_paused_job(self.resume_file, self.job, completed)
                                self.saved_job = self.job, completed
                            else:
                                self.job.remove_parts()
                                self.resume_file.unlink(missing_ok=True)
                                self.saved_job = None
                        except OSError as exc:
                            self.status.set(f"Auftragsstand konnte nicht aktualisiert werden. · {exc}")
                    self.set_busy(False)
                    if self.closing and self.keep_saved_job and (protocol or failed):
                        self.closing = False
                        self.keep_saved_job = False
                        self.saved_job = self.job, {k: v for k, v in self.result_details.items() if v.output}
                        self.update_pause_button()
                        error = next((r for r in self.result_details.values() if r.error), None)
                        self.show_export_error("Export", error.error if error else message,
                                               error.log if error else protocol)
                        continue
                    if self.closing:
                        continue
                    if success and not failed and not message and not self.cancel.is_set():
                        self.play_ready_sound()
                        if self.preloads.active:
                            self.finish_after_downloads = True
                        elif self.completion.finished():
                            return
                    else:
                        self.completion.choice.set(CHOICES[0])
                    if protocol:
                        self.show_export_error("Export", message, protocol)
        except queue.Empty:
            pass
        self.preloads.tick()
        if self.closing and not self.busy and not self.preloads.active:
            self.root.destroy()
            return
        if self.finish_after_downloads and not self.preloads.active and not self.busy:
            self.finish_after_downloads = False
            if not self.closing and self.completion.finished():
                return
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
        dialog.withdraw()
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

        DialogButton(actions, text=translate("Protokoll öffnen"), command=open_log).pack(side="left")
        close = DialogButton(actions, text=translate("Schließen"), command=dialog.destroy, style="Primary.TButton")
        close.pack(side="right", padx=(10, 0))
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - dialog.winfo_reqheight()) // 2
        dialog.geometry(f"+{max(0, x)}+{max(0, y)}")
        dialog.deiconify()
        dialog.update_idletasks()
        dialog.grab_set()
        close.focus_set()

    def stop(self):
        self.cancel.set()
        self.status.set("Letzter Sicherungsstand bleibt erhalten …" if self.keep_saved_job else "Wird abgebrochen …")
        self.remaining.set("")
        self.cancel_button.configure(state="disabled")
        self.update_pause_button()

    def close(self):
        if self.closing:
            if self.busy and self.keep_saved_job and not self.cancel.is_set():
                self.stop()
            return
        if self.busy and self.paused and not self.cancel.is_set():
            if not messagebox.askyesno(
                "Scalerina",
                translate("Auftrag speichern und Scalerina schließen? Fertige Videos und gesicherte Bilder bleiben erhalten."),
                parent=self.root, language=self.language, action=('Speichern und schließen', 'Save and close'),
            ):
                return
            # The export thread owns the durable job and its completed-file list.
            self.keep_saved_job = True
        elif self.busy and not self.cancel.is_set():
            if not messagebox.askyesno("Scalerina", translate("Laufenden Auftrag abbrechen und Scalerina schließen?"),
                                       parent=self.root, language=self.language, action=('Beenden und schließen', 'Stop and close')):
                return
        if self.preloads.active:
            if not messagebox.askyesno("Scalerina", translate("Modelldownloads abbrechen und Scalerina schließen?"),
                                       parent=self.root, language=self.language, action=('Beenden und schließen', 'Stop and close')):
                self.keep_saved_job = False
                return
            self.preloads.abort()
        self.closing = True
        self.probe_cancel.set()
        self.completion.cancel()
        if self.crop_preview is not None:
            self.crop_preview.close()
        self.persist()
        if self.busy and self.keep_saved_job:
            self.pause_button.configure(state="disabled")
            self.cancel_button.configure(text=translate("Jetzt beenden"), state="normal")
            self.status.set("Auftrag wird gesichert …")
            self.remaining.set("")
            self.bar.configure(mode="indeterminate")
            self.bar.start(12)
            self.cancel.save_and_close()
        elif self.busy:
            self.stop()
            self.status.set("Programm wird beendet …")
        elif not self.preloads.active:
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
            messagebox.showinfo("Scalerina", "Scalerina ist bereits geöffnet.\nScalerina is already open.")
            return
    try:
        if os.name != "nt":
            import fcntl
            folder = APP_DIR / "logs"
            folder.mkdir(exist_ok=True)
            lock = (folder / "application.lock").open("a+b")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                messagebox.showinfo("Scalerina", "Scalerina ist bereits geöffnet.\nScalerina is already open.")
                return
        windows_dpi.enable_dpi()
        tk_root = tk.Tk()
        tk_root.withdraw()
        if sys.platform.startswith("linux"):
            tk_root.update_idletasks()
        tk_root.attributes("-alpha", 0.0)
        App(tk_root)
        tk_root.update_idletasks()
        tk_root.deiconify()
        tk_root.update()
        if sys.platform.startswith("linux"):
            if not tk_root.winfo_viewable():
                tk_root.wait_visibility()
            painted = tk.BooleanVar(master=tk_root)
            tk_root.after_idle(lambda: tk_root.after(32, painted.set, True))
            tk_root.wait_variable(painted)
            tk_root.update_idletasks()
        if tk_root.tk.call("info", "commands", str(tk_root)):
            tk_root.update_idletasks()
            tk_root.attributes("-alpha", 1.0)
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
