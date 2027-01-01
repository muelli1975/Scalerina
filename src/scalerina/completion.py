"""Optional session-only action after a successful export."""
import ui_standard as ui
from dialog_buttons import DialogButton
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
import app_dialogs as messagebox

from language import translate
from theme import APP_BG

NOTHING, CLOSE, SHUTDOWN = CHOICES = ("Nichts tun", "Scalerina beenden", "Computer herunterfahren")


def request_shutdown():
    options = {}
    if sys.platform == "win32":
        command = [str(Path(os.environ.get("SystemRoot", r"C:\Windows")) /
                       "System32" / "shutdown.exe"), "/s", "/t", "0"]
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    elif sys.platform == "darwin":
        command = ["/usr/bin/osascript", "-e", 'tell application "System Events" to shut down']
    else:
        command = ["systemctl", "poweroff"]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=15, **options)
    if result.returncode:
        raise OSError((result.stderr or result.stdout).strip() or
                      translate("Das Betriebssystem hat das Herunterfahren abgelehnt."))


class Completion:
    def __init__(self, owner):
        self.owner = owner
        self.choice = tk.StringVar(master=owner.root, value=NOTHING)
        self.dialog = None
        self.timer = None
        self.requesting = False

    def finished(self):
        action = self.choice.get()
        if action == NOTHING:
            return False
        self.choice.set(NOTHING)
        if action == CLOSE:
            self.owner.close()
            return self.owner.closing
        self.countdown()
        return False

    def countdown(self):
        root = self.owner.root
        dialog = self.dialog = tk.Toplevel(root, background=APP_BG)
        dialog.withdraw()
        from titlebar import set_program_icon
        set_program_icon(dialog)
        dialog.title(translate(SHUTDOWN))
        dialog.transient(root)
        dialog.resizable(False, False)
        body = ttk.Frame(dialog, padding=ui.INSET)
        body.pack(fill="both", expand=True)
        self.note = ttk.Label(body, wraplength=380, justify="left")
        self.note.pack(anchor="w", pady=(0, ui.INSET))
        self.cancel_button = DialogButton(body, text=translate("Abbrechen"), command=self.cancel)
        self.cancel_button.pack(anchor="e")
        dialog.protocol("WM_DELETE_WINDOW", self.cancel)
        dialog.bind("<Escape>", lambda _event: self.cancel())
        self.deadline = time.monotonic() + 30
        self.tick()
        ui.place_dialog(dialog, 'shutdown')
        dialog.deiconify()
        dialog.grab_set()
        self.cancel_button.focus_set()

    def tick(self):
        self.timer = None
        seconds = math.ceil(self.deadline - time.monotonic())
        if seconds > 0:
            self.note.configure(text=translate(
                "Export erfolgreich. Computer wird in {} Sekunden heruntergefahren.").format(seconds))
            self.timer = self.owner.root.after(250, self.tick)
            return
        if not self.owner.persist():
            self.cancel()
            return
        self.requesting = True
        self.cancel_button.configure(state="disabled")
        self.note.configure(text=translate("Herunterfahren angefordert …"))
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        error = None
        try:
            request_shutdown()
        except (OSError, subprocess.SubprocessError) as exc:
            error = str(exc)
        self.owner.events.put(("shutdown_result", error))

    def cancel(self):
        if self.requesting:
            return
        if self.timer is not None:
            self.owner.root.after_cancel(self.timer)
            self.timer = None
        if self.dialog is not None:
            self.dialog.destroy()
            self.dialog = None

    def completed_shutdown(self, error):
        self.requesting = False
        self.cancel()
        if error is not None:
            messagebox.showerror(translate(SHUTDOWN), translate("Herunterfahren nicht möglich: {}").format(error),
                                 parent=self.owner.root)
            return False
        self.owner.close()
        return self.owner.closing
