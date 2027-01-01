"""Choose and prepare optional models independently of an export."""
import ui_standard as ui
from dialog_buttons import DialogButton
import download_view
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
import webbrowser
from tkinter import ttk

from engine import APP_DIR, Cancelled, LOG, MODELS, check_cancel
from language import translate
from progress_track import ProgressTrack
from progress_text import ProgressText
from setup_backend import (ONNX_WEIGHTS, SetupPlan, format_download_size,
                           provision, setup_plan, valid_size, materialize_models)
from theme import APP_BG, BORDER, GOLD, MUTED, PANEL_BG, TEXT, checkbox
from workflows import METHODS, grouped_methods, methods_for_device


def download_amount(downloads):
    known = sum(size for size in downloads.values() if size is not None)
    if not downloads:
        return translate("Kein Download erforderlich")
    amount = format_download_size(known) if known else ""
    if None in downloads.values():
        unknown = translate("Weitere Downloadgröße unbekannt")
        return f"{amount} + {unknown}" if known else unknown
    return translate("Bis zu {}").format(amount)


# Weight licenses from the notices in licenses/ and the upstream model cards.
LICENSES = {
    "liveaction": "CC BY-NC-SA 4.0", "openproteus": "CC BY-NC 4.0",
    "clearreality": "Modellhinweise", "pulse_fast": "MIT", "purephoto": "CC BY-SA 4.0",
    "spankendata": "CC BY-SA 4.0", "anisd": "CC BY-NC 4.0", "nerve": "Apache 2.0",
    "nomos": "CC BY 4.0", "nomos_strong": "CC BY 4.0", "nomos_uni": "CC BY 4.0",
    "nomos_multijpg": "CC BY 4.0", "nomos_multijpg_ldl": "CC BY 4.0", "lsdir_c3": "CC BY 4.0",
    "real_general": "BSD 3-Clause", "real_wdn": "BSD 3-Clause", "remaster_drunet": "MIT",
    "rgb_max_denoise": "CC BY-NC-SA 4.0", "fastvr": "Apache 2.0", "flashvsr_turbo": "Apache 2.0",
    "recavsr": "Modellhinweise",
}


MODEL_NOTICES = {
    "liveaction": "LiveActionV1-SPAN-Model.txt",
    "openproteus": "OpenProteus-Compact-Model.txt",
    "clearreality": "ClearRealityV1-Model.txt",
    "purephoto": "PurePhoto-SPAN-Model.txt",
    "spankendata": "SPANkendata-Model.txt",
    "anisd": "AniSD-SPAN-Model.txt",
    "nerve": "NERVE-OTF-GAN-Model.txt",
    "nomos": "Nomos8k-SPAN-OTF-Medium-Model.txt",
    "nomos_strong": "Nomos8k-SPAN-OTF-Strong-Model.txt",
    "nomos_uni": "NomosUni-Compact-OTF-Medium-Model.txt",
    "nomos_multijpg": "NomosUni-SPAN-MultiJPG-Model.txt",
    "nomos_multijpg_ldl": "NomosUni-SPAN-MultiJPG-LDL-Model.txt",
    "lsdir_c3": "LSDIR-Compact-C3-Model.txt",
    "real_general": "RealESR-General-v3-Model.txt",
    "real_wdn": "RealESR-General-WDN-v3-Model.txt",
    "remaster_drunet": "Remaster-DRUNet-Model.txt",
    "rgb_max_denoise": "RGB-max-Denoise-Model.txt",
    "pulse_fast": "PULSE-MIT.txt",
}
MODEL_PAGES = {
    "fastvr": "https://huggingface.co/chenxx89/FastVR#license",
    "flashvsr_turbo": "https://huggingface.co/ruchangyao/FlashVSR_plus",
    "recavsr": "https://huggingface.co/PedroMarinhoDev/ReCaVSR-ComfyUI#license",
}

@dataclass
class PreloadOption:
    plan: SetupPlan
    models_ready: bool


def inspect_option(method, device, cancel):
    plan = setup_plan((method,), device, cancel, lambda *_: None, sizes_only=True)
    ready = not plan.files[method]
    if method in ONNX_WEIGHTS:
        weight = ONNX_WEIGHTS[method]
        ready = ready and valid_size(MODELS / "onnx" / weight.path, weight.size)
    return PreloadOption(plan, ready)


class PreloadDialog(tk.Toplevel):
    def __init__(self, parent, device, excluded):
        super().__init__(parent, bg=APP_BG)
        self.withdraw()
        from titlebar import set_program_icon
        set_program_icon(self)
        download_view.refresh_download_caption(self)
        self.transient(parent)
        self.title(translate("Modelle vorab laden …"))
        self.resizable(False, False)
        self.device = device
        self.result = {}
        self.options = {}
        self.values = {}
        self.touched = set()
        self.errors = {}
        self.cancel = Event()
        self.events = Queue()
        self.timer = None
        viewport = download_view.SelectionViewport(self, APP_BG)
        body = viewport.content
        groups = list(grouped_methods(methods_for_device(device)))
        split = max(1, len(groups) // 2)
        for column, sections in enumerate((groups[:split], groups[split:])):
            panel = tk.Frame(body, bg=PANEL_BG, padx=ui.INSET, pady=ui.GAP_CONTROL)
            panel.grid(row=0, column=column, padx=(ui.GAP_CONTROL if column else 0, 0), sticky="nsew")
            for index, (category, methods) in enumerate(sections):
                ttk.Label(panel, text=translate(category), background=PANEL_BG).pack(
                    anchor="w", pady=(8 if index else 0, 4))
                for method in methods:
                    self.add_model(panel, method, excluded)

        footer = tk.Frame(self, bg=APP_BG, padx=ui.INSET, pady=ui.GAP_CONTROL)
        footer.pack(side="bottom", fill="x", before=viewport)
        self.download_list = download_view.PreloadDownloadList(footer, 'en' if translate('Abbrechen') == 'Cancel' else 'de')
        self.download_list.pack(fill='x', pady=(0, ui.GAP_LABEL))
        self.total = tk.StringVar(self)
        self.runtime = tk.StringVar(self)
        for value in (self.total, self.runtime):
            tk.Label(footer, textvariable=value, bg=APP_BG, fg=MUTED, justify="left",
                     wraplength=650).pack(anchor="w", pady=(0, ui.GAP_CONTROL))
        actions = tk.Frame(footer, bg=APP_BG)
        actions.pack(fill="x")
        DialogButton(actions, text=translate("Alle auswählen"),
                   command=lambda: self.select_all(True)).pack(side="left")
        DialogButton(actions, text=translate("Auswahl leeren"),
                   command=lambda: self.select_all(False)).pack(side="left", padx=ui.HALF_CONTROL)
        cancel = DialogButton(actions, text=translate("Abbrechen"), command=self.destroy)
        self.submit = DialogButton(actions, text=translate("Vorab laden"), command=self.apply, style="Primary.TButton")
        self.submit.pack(side="right")
        cancel.pack(side="right", padx=ui.HALF_CONTROL)
        self.bind("<Escape>", lambda _: self.destroy())
        self.update_total()
        viewport.fit(footer)
        self.update_idletasks()
        # A withdrawn Tk window may still report its provisional canvas size.
        # Size and position must refer to the same fully laid-out client area.
        size = self.winfo_reqwidth(), self.winfo_reqheight()
        self.geometry(f'{size[0]}x{size[1]}')
        ui.place_dialog(self, 'preload', size)
        self.deiconify()
        self.timer = self.after(50, self.poll)
        Thread(target=self.scan, args=(tuple(self.values),), daemon=True).start()

    def add_model(self, panel, method, excluded):
        row = tk.Frame(panel, bg=PANEL_BG)
        row.pack(fill="x", pady=(0, ui.GAP_LABEL))
        value = tk.BooleanVar(self)
        control = checkbox(row, METHODS[method].name, value, lambda m=method: self.changed(m))
        # Dense catalogue rows use the checkbox height. The main form
        # keeps its regular row height and the footer stays visible.
        control.configure(bg_color=PANEL_BG, height=24)
        control.pack(side="left")
        note = translate(LICENSES[method])
        if method == excluded:
            control.configure(state="disabled")
            note = translate("Im Export")
        else:
            self.values[method] = value
        notice = tk.Label(row, text=note, bg=PANEL_BG, fg=MUTED, padx=6)
        notice.pack(side="right")
        if method != excluded:
            if method in MODEL_PAGES:
                url = MODEL_PAGES[method]
            else:
                folder = APP_DIR / "licenses"
                if not folder.is_dir():
                    folder = APP_DIR.parent / "licenses"
                url = (folder / MODEL_NOTICES[method]).as_uri()
            notice.configure(cursor="hand2")
            notice.bind("<Button-1>", lambda _: webbrowser.open(url))

    def scan(self, methods):
        for method in methods:
            try:
                option = inspect_option(method, self.device, self.cancel)
            except Cancelled:
                return
            except Exception as exc:
                self.events.put((method, None, str(exc)))
            else:
                self.events.put((method, option, None))

    def poll(self):
        self.timer = None
        try:
            while True:
                method, option, error = self.events.get_nowait()
                if error is not None:
                    self.errors[method] = error
                else:
                    self.options[method] = option
                    if option.models_ready and method not in self.touched:
                        self.values[method].set(True)
        except Empty:
            pass
        self.update_total()
        if len(self.options) + len(self.errors) < len(self.values):
            self.timer = self.after(75, self.poll)

    def destroy(self):
        self.cancel.set()
        if self.timer is not None:
            self.after_cancel(self.timer)
        super().destroy()

    def changed(self, method):
        self.touched.add(method)
        self.update_total()

    def select_all(self, selected):
        self.touched.update(self.values)
        for value in self.values.values():
            value.set(selected)
        self.update_total()

    def selection(self):
        return [m for m, value in self.values.items() if value.get()]

    def update_total(self):
        selected = self.selection()
        options = [self.options[m] for m in selected if m in self.options]
        downloads = {k: v for option in options for k, v in option.plan.downloads.items()}
        runtimes = dict.fromkeys(k for option in options for k in option.plan.runtimes)
        amount = download_amount(downloads) if selected else translate("Keine Auswahl")
        if len(self.options) + len(self.errors) < len(self.values):
            amount += " · " + translate("Modelldateien werden geprüft …")
        self.download_list.update_rows([(translate(name), size) for name, size in downloads.items()])
        if downloads:
            amount = translate("Modelldateien werden geprüft …") if len(self.options) + len(self.errors) < len(self.values) else ""
        self.total.set(" · ".join(filter(None, (translate("Berechnung: {}").format(self.device), amount))))
        status = ""
        if options:
            status = (translate("Laufzeit wird eingerichtet: {}").format(", ".join(translate(k) for k in runtimes))
                      if runtimes else translate("Laufzeit bereits eingerichtet"))
        errors = [METHODS[m].name + " · " + translate(self.errors[m]) for m in selected if m in self.errors]
        self.runtime.set("\n".join(errors) if errors else status)
        self.submit.configure(state="normal" if selected and len(options) == len(selected) else "disabled")

    def apply(self):
        selected = self.selection()
        if selected and all(m in self.options for m in selected):
            self.result = {m: self.options[m] for m in selected}
            self.destroy()


def choose(parent, device, excluded):
    dialog = PreloadDialog(parent, device, excluded)
    if not dialog.winfo_viewable():
        dialog.wait_visibility()
    dialog.grab_set()
    dialog.focus_set()
    parent.wait_window(dialog)
    return dialog.result


class ModelDownloads:
    def __init__(self, app):
        self.app = app
        self.window = None
        self.active = self.installing = False
        self.pending = None
        self.methods = ()
        self.message = self.detail = ""
        self.answer = None
        self.fetching = set()
        self.choosing = False

    def conflicts(self, method):
        return self.active and (self.installing or method in self.fetching)

    def show_window(self):
        if self.window.state() == 'withdrawn':
            ui.place_dialog(self.window, 'downloads')
        self.window.deiconify()

    def open(self):
        if self.window is not None:
            self.show_window()
            self.window.lift()
            return
        if self.choosing or self.app.closing:
            return
        device = self.app.device.get()
        excluded = self.app.job.method if self.app.busy else None
        self.choosing = True
        try:
            options = choose(self.app.root, device, excluded)
        finally:
            self.choosing = False
        if not options or self.app.closing:
            return
        self.methods = tuple(sorted((m for m, option in options.items() if not option.models_ready or option.plan.runtimes),
                                    key=lambda m: not options[m].plan.files[m]))
        self.fetching = {m for m, option in options.items() if option.plan.files[m]}
        self.device = device
        self.approved = {k: v for option in options.values() for k, v in option.plan.downloads.items()}
        self.active = True
        self.cancel = Event()
        self.failures = []
        self.window = tk.Toplevel(self.app.root)
        self.window.withdraw()
        from titlebar import set_program_icon
        set_program_icon(self.window)
        self.window.transient(self.app.root)
        self.window.protocol("WM_DELETE_WINDOW", self.dismiss)
        self.window.configure(bg=APP_BG, padx=14, pady=12)
        self.window.resizable(False, False)
        self.window.bind("<Escape>", lambda _: self.dismiss())
        panel = tk.Frame(self.window, bg=PANEL_BG, padx=ui.INSET, pady=ui.GAP_CONTROL)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1, minsize=424)
        self.label = ProgressText(panel, bg=PANEL_BG, fg=TEXT)
        self.label.grid(row=0, column=0, sticky="ew")
        self.bar = ProgressTrack(panel, PANEL_BG, GOLD, BORDER)
        self.bar.grid(row=1, column=0, sticky="ew", pady=ui.HALF_CONTROL)
        self.details = ProgressText(panel, bg=PANEL_BG, fg=MUTED)
        self.details.grid(row=2, column=0, sticky="ew")
        # Show multi-file consent in the space already reserved for details.
        self.extra_frame = tk.Frame(panel, bg=PANEL_BG)
        self.extra_text = tk.Text(self.extra_frame, wrap="char", takefocus=True, bd=0,
                                  highlightthickness=0, bg=PANEL_BG, fg=TEXT,
                                  font=self.label.cget("font"), padx=1, pady=1)
        extra_bar = ttk.Scrollbar(self.extra_frame, orient="vertical", command=self.extra_text.yview)
        extra_bar.pack(side="right", fill="y")
        self.extra_text.configure(yscrollcommand=extra_bar.set)
        self.extra_text.pack(fill="both", expand=True)
        actions = tk.Frame(self.window, bg=APP_BG)
        actions.pack(fill="x", pady=(ui.GAP_CONTROL, 0))
        self.hide = DialogButton(actions, command=self.dismiss)
        self.hide.pack(side="left")
        self.stop = DialogButton(actions, command=self.abort)
        self.stop.pack(side="right", padx=(ui.GAP_LABEL, ui.GAP_CONTROL))
        self.accept = DialogButton(actions, style="Primary.TButton", command=self.approve_extra)
        self.progress(None, None, "Modelldateien werden geprüft …")
        self.show_window()
        self.app.update_download_controls()
        Thread(target=self.prepare, args=(False,), daemon=True).start()

    def localize(self):
        if self.window is not None:
            self.window.title(translate("Modelldownloads"))
            self.hide.configure(text=translate("Ausblenden" if self.active else "Schließen"))
            self.stop.configure(text=translate("Abbrechen"))
            self.accept.configure(text=translate("Herunterladen"))
            self.label.set_text(translate(self.message))
            self.details.set_text("\n".join(translate(line) for line in self.detail.splitlines()))

    def dismiss(self):
        if self.active:
            self.window.withdraw()
        else:
            self.window.destroy()
            self.window = None
            self.app.update_download_controls()

    def abort(self):
        if self.active:
            self.cancel.set()
            self.answer = None
            self.accept.pack_forget()
            self.extra_frame.place_forget()
            self.stop.configure(state="disabled")
            self.progress(None, None, "Wird abgebrochen …")

    def progress(self, done, total, message):
        self.message, self.detail = message, ""
        if done is not None:
            filename, separator, detail = message.partition(" · ")
            self.message = filename
            self.detail = detail if separator else ""
        self.bar.set(100 * done / total if total else None)
        self.localize()

    def ask(self, downloads, reply):
        self.answer = reply
        self.message = "Zusätzlicher Download"
        self.detail = "\n".join(f"{name} · {format_download_size(size) if size is not None else 'Downloadgröße noch unbekannt'}"
                                for name, size in downloads)
        self.bar.set(0)
        self.localize()
        if len(downloads) > 1:
            self.extra_text.configure(state="normal")
            self.extra_text.delete("1.0","end")
            self.extra_text.insert("1.0",self.detail)
            self.extra_text.configure(state="disabled")
            self.extra_frame.place(in_=self.details, relwidth=1, relheight=1)
            self.extra_frame.lift()
        self.accept.pack(side="right", before=self.stop)
        self.show_window()
        self.window.lift()

    def approve_extra(self):
        if self.answer is not None:
            self.answer.put_nowait(True)
            self.answer = None
        self.accept.pack_forget()
        self.extra_frame.place_forget()

    def prepare(self, install):
        pending = []
        def update(*data):
            self.app.events.put(("preload_progress", *data))

        def approve(items):
            extra = [(k, v) for k, v in items if k not in self.approved or
                     (self.approved[k] is not None and (v is None or v > self.approved[k]))]
            if extra and not self.app.ask_downloads(extra, self.cancel, preloading=True):
                self.cancel.set()
                return False
            self.approved.update(extra)
            return True

        try:
            for method in self.methods:
                check_cancel(self.cancel)
                update(None, None, METHODS[method].name)
                try:
                    if install:
                        provision((method,), self.cancel, update, approve_downloads=approve, device=self.device)
                    else:
                        plan = setup_plan((method,), self.device, self.cancel, update, sizes_only=True)
                        if not approve(plan.downloads.items()):
                            break
                        materialize_models((method,), plan, self.cancel, update, approve)
                        pending.append(method)
                except Cancelled:
                    raise
                except Exception as exc:
                    LOG.exception("Modelldownload: %s", method)
                    self.failures.append(f"{METHODS[method].name} · {exc}")
        except Cancelled:
            pass
        finally:
            self.app.events.put(("preload_stage_done", pending))

    def tick(self):
        if self.pending is None:
            return
        if self.cancel.is_set():
            self.finish()
        elif not self.app.busy:
            self.methods, self.pending = tuple(self.pending), None
            self.installing = True
            self.app.update_download_controls()
            Thread(target=self.prepare, args=(True,), daemon=True).start()

    def stage_done(self, pending):
        self.fetching.clear()
        if not pending or self.cancel.is_set():
            self.finish()
        else:
            self.pending = pending
            if self.app.busy:
                self.progress(None, None, "Einrichtung startet nach dem laufenden Export.")
            self.tick()

    def finish(self):
        self.active = self.installing = False
        self.pending = None
        success = not self.cancel.is_set() and not self.failures
        self.answer = None
        self.accept.pack_forget()
        self.extra_frame.place_forget()
        self.bar.set(100 if success else 0)
        self.message = ("Einrichtung abgeschlossen." if success else
                        "Einrichtung abgebrochen. Teil-Downloads bleiben erhalten." if self.cancel.is_set() else
                        "Vorab-Laden mit Fehlern.")
        self.detail = "\n".join(self.failures)
        self.stop.pack_forget()
        self.hide.pack_forget()
        self.hide.pack(side="right")
        self.localize()
        if self.window.state() == "withdrawn":
            if self.failures and not self.app.closing:
                self.show_window()
            else:
                self.dismiss()
        self.app.update_download_controls()
