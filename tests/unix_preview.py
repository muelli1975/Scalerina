"""Exercise native startup and the default device using the extracted preview."""
from pathlib import Path
import subprocess
import sys
import time
import tkinter as tk

folder = Path(sys.argv[1])
sys.path.insert(0, str(folder / "_internal"))
from app import App, DEVICES
from workflows import CPU_DEVICE, METHODS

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
assert DEVICES == (CPU_DEVICE,) and app.device.get() == CPU_DEVICE
assert app.methods() == ("purephoto",)
assert len(app.method_combo["values"]) == len(METHODS) == int(app.method_combo["height"])
app.close()
