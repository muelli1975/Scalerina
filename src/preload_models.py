"""Choose and prepare optional models independently of an export."""
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk

from engine import Cancelled, check_cancel
from language import translate
from setup_backend import ONNX_TWO_PASS_WEIGHTS, format_download_size, install_onnx_model, provision, setup_plan
from workflows import LANCZOS, METHODS, methods_for_device


def download_amount(downloads):
    known = sum(size for size in downloads.values() if size is not None)
    if not downloads:
        return translate("Kein Download erforderlich")
    amount = format_download_size(known) if known else ""
    if None in downloads.values():
        unknown = translate("Weitere Downloadgröße unbekannt")
        return f"{amount} + {unknown}" if known else unknown
    return translate("Bis zu {}").format(amount)


def choose(parent, device, selected, excluded):
    dialog = tk.Toplevel(parent)
    dialog.title(translate("Modelle vorab laden …"))
    dialog.transient(parent)
    body = ttk.Frame(dialog, padding=12)
    body.pack(fill="both", expand=True)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(1, weight=1)
    ttk.Label(body, text=translate("Verfahren") + " · " + device).grid(row=0, column=0, sticky="w")
    rows = ttk.Treeview(body, columns=("name", "status"), show="headings", selectmode="browse", height=12)
    rows.heading("name", text=translate("Verfahren"))
    rows.heading("status", text=translate("Downloads und Einrichtung"))
    rows.column("name", width=265, minwidth=160)
    rows.column("status", width=290, minwidth=170)
    rows.grid(row=1, column=0, sticky="nsew", pady=6)
    scroll = ttk.Scrollbar(body, orient="vertical", command=rows.yview)
    scroll.grid(row=1, column=1, sticky="ns", pady=6)
    rows.configure(yscrollcommand=scroll.set)
    total = tk.StringVar(dialog)
    ttk.Label(body, textvariable=total).grid(row=2, column=0, sticky="w")
    buttons = ttk.Frame(body)
    buttons.grid(row=3, column=0, sticky="ew", pady=(8, 0))
    plans, result, chosen = {}, [], set()
    cancel, events = Event(), Queue()
    methods = tuple(m for m in methods_for_device(device) if m != LANCZOS and m != excluded)
    for method in methods:
        rows.insert("", "end", iid=method, values=("", translate("Wird geprüft …")))
    if selected in methods:
        chosen.add(selected)
        rows.focus(selected)
        rows.see(selected)

    def update(*_):
        for method in methods:
            mark = '☑' if method in chosen else '☐'
            rows.set(method, 'name', f'{mark}  {METHODS[method].name}')
        selection = chosen
        ready = bool(selection) and all(m in plans for m in selection)
        submit.configure(state="normal" if ready else "disabled")
        if ready:
            downloads = {k: v for m in selection for k, v in plans[m].downloads.items()}
            total.set(download_amount(downloads))
        else:
            total.set(translate("Wird geprüft …") if selection else "")

    def apply():
        if chosen and all(m in plans for m in chosen):
            result.extend((m, plans[m]) for m in methods if m in chosen)
            dialog.destroy()

    def toggle(method):
        if method:
            chosen.symmetric_difference_update((method,))
            update()

    def select_all(value):
        chosen.clear()
        if value:
            chosen.update(methods)
        update()

    ttk.Button(buttons, text=translate("Alle auswählen"), command=lambda: select_all(True)).pack(side="left")
    ttk.Button(buttons, text=translate("Auswahl leeren"),
               command=lambda: select_all(False)).pack(side="left", padx=4)
    submit = ttk.Button(buttons, text=translate("Vorab laden"), command=apply, style="Primary.TButton")
    submit.pack(side="right")
    ttk.Button(buttons, text=translate("Abbrechen"), command=dialog.destroy).pack(side="right", padx=4)
    rows.bind("<ButtonRelease-1>", lambda event: toggle(rows.identify_row(event.y)))
    rows.bind("<space>", lambda _: toggle(rows.focus()))
    dialog.bind("<Return>", lambda _: apply())
    dialog.bind("<Escape>", lambda _: dialog.destroy())
    update()

    def scan():
        for method in methods:
            try:
                plan = setup_plan((method,), device, cancel, lambda *_: None)
                events.put((method, plan, None))
            except Cancelled:
                return
            except Exception as exc:
                events.put((method, None, str(exc)))

    def poll():
        try:
            while True:
                method, plan, error = events.get_nowait()
                if plan is not None:
                    plans[method] = plan
                rows.set(method, "status", error or download_amount(plan.downloads))
                update()
        except Empty:
            pass
        nonlocal timer
        timer = dialog.after(100, poll)

    def cleanup(event):
        if event.widget is dialog:
            cancel.set()
            dialog.after_cancel(timer)

    dialog.bind("<Destroy>", cleanup)
    timer = dialog.after(50, poll)
    Thread(target=scan, daemon=True).start()
    dialog.grab_set()
    parent.wait_window(dialog)
    return dict(result)


class ModelDownloads:
    def __init__(self, app):
        self.app = app
        self.window = None
        self.active = self.installing = False
        self.pending = None
        self.methods = ()
        self.message = ""
        self.choosing = False

    def conflicts(self, method):
        return self.active and (self.installing or method in self.methods)

    def open(self):
        if self.window is not None:
            self.window.deiconify()
            self.window.lift()
            return
        if self.choosing or self.app.closing:
            return
        device = self.app.device.get()
        excluded = self.app.job.method if self.app.busy else None
        self.choosing = True
        try:
            plans = choose(self.app.root, device, self.app.method.get(), excluded)
        finally:
            self.choosing = False
        if not plans or self.app.closing:
            return
        self.methods = tuple(plans)
        self.device = device
        self.approved = {k: v for plan in plans.values() for k, v in plan.downloads.items()}
        if self.approved and not self.app.confirm_downloads(tuple(self.approved.items())):
            return
        self.active = True
        self.cancel = Event()
        self.failures = []
        self.window = tk.Toplevel(self.app.root)
        self.window.transient(self.app.root)
        self.window.protocol("WM_DELETE_WINDOW", self.dismiss)
        body = ttk.Frame(self.window, padding=12)
        body.pack(fill="both", expand=True)
        self.label = ttk.Label(body, wraplength=500, justify="left")
        self.label.pack(anchor="w", fill="x")
        self.bar = ttk.Progressbar(body, length=460)
        self.bar.pack(fill="x", pady=8)
        self.hide = ttk.Button(body, command=self.dismiss)
        self.hide.pack(side="right")
        self.stop = ttk.Button(body, command=self.abort)
        self.stop.pack(side="right", padx=5)
        self.progress(None, None, "Wird geprüft …")
        self.localize()
        self.app.update_download_controls()
        Thread(target=self.prepare, args=(False,), daemon=True).start()

    def localize(self):
        if self.window is not None:
            self.window.title(translate("Modelldownloads …"))
            self.hide.configure(text=translate("Ausblenden" if self.active else "Schließen"))
            self.stop.configure(text=translate("Abbrechen"))
            self.label.configure(text=translate(self.message))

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
            self.stop.configure(state="disabled")
            self.progress(None, None, "Wird abgebrochen …")

    def progress(self, done, total, message):
        self.message = message
        self.label.configure(text=translate(message))
        if total:
            self.bar.stop()
            self.bar.configure(mode="determinate", value=100 * done / total)
        elif self.bar.cget("mode") != "indeterminate":
            self.bar.configure(mode="indeterminate")
            self.bar.start(12)

    def prepare(self, install):
        pending = []
        def update(*data):
            self.app.events.put(("preload_progress", *data))

        def approve(items):
            extra = [(k, v) for k, v in items if k not in self.approved or
                     (self.approved[k] is not None and (v is None or v > self.approved[k]))]
            if extra and not self.app.ask_downloads(extra, self.cancel):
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
                        if method in ONNX_TWO_PASS_WEIGHTS:
                            install_onnx_model(ONNX_TWO_PASS_WEIGHTS[method], self.cancel, update)
                    else:
                        plan = setup_plan((method,), self.device, self.cancel, update)
                        if not approve(plan.downloads.items()):
                            break
                        for file in plan.files[method]:
                            file.fetch(self.cancel, update)
                        pending.append(method)
                except Cancelled:
                    raise
                except Exception as exc:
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
        self.bar.stop()
        success = not self.cancel.is_set() and not self.failures
        self.bar.configure(mode="determinate", value=100 if success else 0)
        self.message = ("Einrichtung abgeschlossen." if success else
                        "Einrichtung abgebrochen. Teil-Downloads bleiben erhalten." if self.cancel.is_set() else
                        "\n".join(self.failures))
        self.stop.pack_forget()
        self.localize()
        if self.window.state() == "withdrawn":
            if self.failures and not self.app.closing:
                self.window.deiconify()
            else:
                self.dismiss()
        self.app.update_download_controls()
