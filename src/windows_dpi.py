"""Use the Windows display DPI before Tk measures fonts and window geometry."""
import ctypes
import sys
from tkinter import font


def enable_dpi():
    if sys.platform != 'win32':
        return
    user = ctypes.windll.user32
    # Per-monitor v2 must be requested before creating the first Tk window.
    set_context = getattr(user, 'SetProcessDpiAwarenessContext', None)
    if not set_context or not set_context(ctypes.c_void_p(-4)):
        ctypes.windll.shcore.SetProcessDpiAwareness(2)


def sync_dpi(root):
    if sys.platform == 'win32':
        user = ctypes.windll.user32
        dpi = user.GetDpiForWindow(ctypes.c_void_p(root.winfo_id()))
        if dpi:
            root.tk.call('tk', 'scaling', dpi / 72)


def scale_theme(app, style):
    px = app.layout_px
    style.configure('Treeview', rowheight=px(24))
    for role in ('TButton', 'TMenubutton'):
        style.configure(role, padding=(px(9), px(5)))
    style.configure('TCombobox', arrowsize=px(15))
    style.configure('TScrollbar', arrowsize=px(15))
    style.configure('Horizontal.TProgressbar', thickness=px(12))


def fit_choices(app):
    # A character count alone cannot guarantee room for translated strings.
    from language import ENGLISH
    for choice in app.choices:
        box = choice.combo
        f = font.Font(root=box, font=box.cget('font'))
        unit = max(1, f.measure('0'))
        labels = [str(x) for x in choice.values]
        longest = max(f.measure(t) for v in labels for t in (v, ENGLISH.get(v, v)))
        box.configure(width=max(int(box.cget('width')), (longest + unit - 1) // unit + 1))
