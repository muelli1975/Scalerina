"""Exercise native startup and the default device using the extracted preview."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tkinter as tk

folder = Path(sys.argv[1])
sys.path.insert(0, str(folder / "_internal"))
from app import App, DEVICES
from version import VERSION
from workflows import CPU_DEVICE, METHODS

manifest = json.loads((folder / "_internal" / "portable_preview.json").read_text(encoding="utf-8"))
assert manifest == {"version": VERSION, "revision": os.environ.get("GITHUB_SHA", ""), "flashvsr_turbo": False}

entry = folder / ("Scalerina.app/Contents/MacOS/Scalerina" if sys.platform == "darwin" else "Start.sh")
with subprocess.Popen([entry], cwd=folder.parent) as process:
    try:
        time.sleep(3)
        assert process.poll() is None, "The native starter exited at launch"
    finally:
        process.terminate()
        process.wait(timeout=10)
window = tk.Tk()
app = App(window)
window.update()
if window.tk.call("tk", "windowingsystem") == "x11":
    assert app.program_icon.width() > 0
assert DEVICES == (CPU_DEVICE,) and app.device.get() == CPU_DEVICE
assert app.methods() == ("nomos_strong",)
assert set(app.method_menu.choices) == set(METHODS)
assert app.full.get()
app.close()
