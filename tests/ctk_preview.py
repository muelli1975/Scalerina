"""Scalerina B only. Keep the existing commands and canonical export values."""
from math import ceil
import tkinter as tk
from tkinter import font

import customtkinter as ctk

import ui_ctk
from language import ENGLISH


def face(parent):
    family = font.nametofont('TkDefaultFont', root=parent).actual('family')
    return ctk.CTkFont(family=family, size=12)


def fit(control, labels, padding):
    f = font.Font(root=control, font=control._text_label.cget('font'))
    longest = max(f.measure(t) for v in labels for t in (v, ENGLISH.get(v, v)))
    width = ceil(longest / control._get_widget_scaling()) + padding
    control.configure(width=max(control.cget('width'), width))


class Button(ui_ctk.CTkButton):
    def __init__(self, parent, *, text, command, style='TButton', state='normal'):
        roles = {'Primary.TButton': 'start', 'Danger.TButton': 'danger'}
        super().__init__(parent, text=text, command=command, state=state,
                         role=roles.get(style, 'normal'), bg_color='#111111',
                         font=face(parent), width=86, height=29)
        variants = {'Abbrechen': 'Jetzt beenden', 'Pausieren': 'Fortsetzen',
                    'Modelle vorab laden …': 'Modelldownloads …'}
        fit(self, (text, variants.get(text, text)), 24)


class Choice(ui_ctk.CTkOptionMenu):
    def __init__(self, parent, *, textvariable=None, values=(), state='readonly', width):
        super().__init__(parent, variable=textvariable, values=list(values),
                         command=self._select, bg_color='#111111', fg_color='#202020',
                         state='disabled' if state == 'disabled' else 'normal',
                         text_color='#f2f2f2', text_color_disabled='#727272',
                         dropdown_fg_color='#181818', dropdown_hover_color='#282828',
                         dropdown_text_color='#f2f2f2', height=26, width=width * 7 + 24,
                         font=face(parent), dropdown_font=face(parent))
        if values:
            fit(self, values, 42)

    def _select(self, value):
        self.event_generate('<<ComboboxSelected>>')

    def current(self, index=None):
        if index is not None:
            self.set(self._values[index])
            return
        return self._values.index(self.get()) if self.get() in self._values else -1

    def bind(self, sequence=None, command=None, add=True):
        if sequence == '<<ComboboxSelected>>':
            return tk.Misc.bind(self, sequence, command, add=add)
        return super().bind(sequence, command, add=add)

    def configure(self, **kwargs):
        if 'textvariable' in kwargs:
            kwargs['variable'] = kwargs.pop('textvariable')
        if kwargs.get('state') == 'readonly':
            kwargs['state'] = 'normal'
        if 'values' in kwargs:
            kwargs['values'] = list(kwargs['values'])
        super().configure(**kwargs)


def fit_choices(app):
    for choice in app.choices:
        fit(choice.combo, choice.values, 42)
