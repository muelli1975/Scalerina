"""Opt-in Windows preview only. The regular application uses its existing UI."""
import ctypes
import sys
import tkinter as tk
from tkinter import font, ttk


def enable_dpi():
    if sys.platform == 'win32':
        # Must run before creating a Tk window. This also covers child dialogs.
        user = ctypes.windll.user32
        if not user.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            ctypes.windll.shcore.SetProcessDpiAwareness(2)


def sync_dpi(root):
    if sys.platform == 'win32':
        user = ctypes.windll.user32
        dpi = user.GetDpiForWindow(ctypes.c_void_p(root.winfo_id()))
        if dpi:
            root.tk.call('tk', 'scaling', dpi / 72)


def scale_theme(app, style):
    px = app.layout_px
    style.configure('Treeview', rowheight=px(25))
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
