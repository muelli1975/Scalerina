"""A stable two-line status field with access to the complete text."""
import tkinter as tk
from tkinter import font


class ProgressText(tk.Label):
    def __init__(self, parent, **options):
        super().__init__(parent, width=1, height=2, anchor='nw', justify='left',
                         takefocus=True, **options)
        self.full_text = ''
        self.popup = None
        self.bind('<Configure>', self._render)
        self.bind('<Enter>', self._show)
        self.bind('<FocusIn>', self._show)
        self.bind('<Leave>', self._hide)
        self.bind('<FocusOut>', self._hide)
        self.bind('<Escape>', self._close_popup)
        self.bind('<Control-c>', self._copy)
        self.bind('<Destroy>', self._hide)

    def set_text(self, text):
        if text != self.full_text:
            self.full_text = text
            self._hide()
            self._render()

    def _render(self, event=None):
        width = self.winfo_width() - 6
        if width <= 0:
            return
        measure = font.Font(root=self, font=self.cget('font')).measure
        lines = self.full_text.splitlines()
        if len(lines) <= 2 and all(measure(line) <= width for line in lines):
            visible = self.full_text
        else:
            text = ' '.join(lines)
            def fit(value, suffix=False):
                lo, hi = 0, len(value)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    part = value[-mid:] if suffix else value[:mid]
                    if measure(part) <= width:
                        lo = mid
                    else:
                        hi = mid - 1
                return lo
            first = fit(text)
            if len(lines) <= 2 and measure(text[first:]) <= width:
                visible = text[:first] + '\n' + text[first:]
            else:
                tail = fit('…' + text, suffix=True)
                while tail and measure('…' + text[-tail:]) > width:
                    tail -= 1
                visible = text[:first] + '\n…' + (text[-tail:] if tail else '')
        self.configure(text=visible)

    def _copy(self, event):
        self.clipboard_clear()
        self.clipboard_append(self.full_text)
        return 'break'

    def _show(self, event):
        if self.popup or not self.full_text or self.cget('text') == self.full_text:
            return
        popup = self.popup = tk.Toplevel(self)
        popup.withdraw()
        popup.overrideredirect(True)
        label = tk.Label(popup, text=self.full_text, justify='left', padx=8, pady=5,
                         bg=self.cget('bg'), fg=self.cget('fg'), relief='solid',
                         borderwidth=1, wraplength=min(640, self.winfo_screenwidth()-32))
        label.pack()
        popup.update_idletasks()
        x = max(0, min(self.winfo_rootx(), self.winfo_screenwidth()-popup.winfo_reqwidth()))
        y = self.winfo_rooty()+self.winfo_height()
        if y + popup.winfo_reqheight() > self.winfo_screenheight():
            y = max(0, self.winfo_rooty()-popup.winfo_reqheight())
        popup.geometry(f'+{x}+{y}')
        popup.deiconify()

    def _hide(self, event=None):
        if self.popup is not None:
            self.popup.destroy()
            self.popup = None

    def _close_popup(self, event):
        if self.popup:
            self._hide()
            return 'break'
