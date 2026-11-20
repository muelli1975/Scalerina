"""Optional crop selection using TransCora's still-frame timeline controls."""
from dataclasses import replace
import io
import queue
import threading
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageEnhance, ImageTk

from engine import Cancelled, preview_frame
from framing import frame_geometry
from language import DisplayText, static_labels, translate
from theme import APP_BG, GOLD_LIGHT, MUTED, SECONDARY_BG
from timeline import Timeline
from titlebar import restyle_tk_titlebar


class CropPreview:
    def __init__(self, parent, source, video, framing, start, duration, on_apply, on_close,
                 parse_time, format_time):
        self.source, self.video, self.framing = source, video, framing
        self.position = framing.position
        self.on_apply, self.on_close = on_apply, on_close
        self.parse_time, self.format_time = parse_time, format_time
        self.start = start
        self.end = min(video.duration, start + duration) if video.duration and duration is not None else (
            video.duration if duration is None else start + duration)
        self.seconds = start
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.generation = 0
        self.closed = False
        self.image = self.photo = self.drag = self.timer = None
        self.display_box = None
        self.dialog = tk.Toplevel(parent, background=APP_BG)
        self.dialog.geometry("820x620")
        self.dialog.minsize(600, 440)
        self.dialog.transient(parent)
        self.dialog.protocol("WM_DELETE_WINDOW", self.close)
        self.dialog.bind("<Escape>", lambda _event: self.close())
        self.dialog.bind("<Destroy>", self.destroyed, add="+")
        self.dialog.bind("<Button-1>", self.leave_field, add="+")

        body = ttk.Frame(self.dialog, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)
        clock = ttk.Frame(body)
        clock.grid(row=0, column=0, sticky="ew")
        ttk.Label(clock, text="Zeitposition").pack(side="left")
        self.time_var = tk.StringVar(value=format_time(start))
        self.displayed_time = self.time_var.get()
        self.time_entry = ttk.Entry(clock, textvariable=self.time_var, width=15, exportselection=False)
        self.time_entry.pack(side="left", padx=8)
        self.time_entry.bind("<Return>", lambda _event: self.request())
        self.time_entry.bind("<FocusOut>", lambda _event: self.time_entry.selection_clear())
        end_label = format_time(self.end) if self.end is not None else "Dauer unbekannt"
        self.end_label = end_label
        self.end_widget = ttk.Label(clock, foreground=MUTED)
        self.end_widget.pack(side="left")
        last = max(start, self.end - 1 / float(video.fps)) if self.end is not None else start
        self.timeline = Timeline(body, from_=start, to=last, command=self.position_changed,
                                 state="normal" if last > start else "disabled")
        self.timeline.grid(row=1, column=0, sticky="ew", pady=(8, 6))
        self.timeline.bind("<ButtonRelease-1>", self.timeline_released, add="+")
        self.timeline.bind("<KeyRelease>", self.timeline_released, add="+")
        self.canvas = tk.Canvas(body, background=SECONDARY_BG, highlightthickness=0, borderwidth=0)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _event: self.render())
        self.canvas.bind("<ButtonPress-1>", self.begin_drag)
        self.canvas.bind("<B1-Motion>", self.drag_to)
        self.canvas.bind("<ButtonRelease-1>", lambda _event: setattr(self, "drag", None))
        self.note = DisplayText(value="Kontrollbild wird geladen …")
        ttk.Label(body, textvariable=self.note, foreground=MUTED, wraplength=760).grid(
            row=3, column=0, sticky="w", pady=(9, 0))
        ttk.Label(body, text="Ein fester Ausschnitt gilt für das gesamte Video.", foreground=MUTED).grid(
            row=4, column=0, sticky="w", pady=(3, 0))
        actions = ttk.Frame(body)
        actions.grid(row=5, column=0, sticky="ew", pady=(12, 0))
        ttk.Button(actions, text="Zentrieren", command=self.center).pack(side="left")
        self.apply_button = ttk.Button(actions, text="Übernehmen", command=self.apply,
                                       style="Primary.TButton", state="disabled")
        self.apply_button.pack(side="right")
        ttk.Button(actions, text="Abbrechen", command=self.close).pack(side="right", padx=(0, 8))
        self.static_labels = static_labels(body)
        self.refresh_language()
        self.dialog.update_idletasks()
        restyle_tk_titlebar(self.dialog)
        self.dialog.grab_set()
        self.timer = self.dialog.after(50, self.poll)
        self.request()

    def refresh_language(self):
        self.dialog.title(translate("Ausschnitt wählen"))
        self.end_widget.configure(text="/ " + translate(self.end_label))
        for widget, text in self.static_labels:
            widget.configure(text=translate(text))
        self.note.refresh()

    def position_changed(self, value):
        self.seconds = float(value)
        self.displayed_time = self.format_time(int(self.seconds))
        self.time_var.set(self.displayed_time)

    def leave_field(self, event):
        if isinstance(self.dialog.focus_get(), ttk.Entry) and not isinstance(event.widget, ttk.Entry):
            self.dialog.focus_set()

    def timeline_released(self, event):
        if event.type == tk.EventType.KeyRelease and event.keysym not in {
                "Left", "Right", "Up", "Down", "Home", "End", "Prior", "Next"}:
            return
        if self.timeline.cget("state") != "disabled":
            self.request()

    def request(self):
        if self.closed:
            return
        entered = self.time_var.get()
        try:
            seconds = self.seconds if entered == self.displayed_time else self.parse_time(entered)
            if seconds < self.start or (self.end is not None and seconds >= self.end):
                raise ValueError
        except (ValueError, OverflowError):
            self.note.set("Bitte eine gültige Zeitposition im gewählten Videoabschnitt eingeben (HH:MM:SS).")
            return
        self.timeline.set(seconds)
        self.seconds = seconds
        self.time_var.set(entered)
        self.displayed_time = entered
        self.cancel.set()
        cancel = self.cancel = threading.Event()
        self.generation += 1
        generation = self.generation
        self.image = None
        self.apply_button.configure(state="disabled")
        self.note.set("Kontrollbild wird geladen …")
        self.render()

        def load():
            try:
                png = preview_frame(self.source, self.video, seconds, cancel)
                if not cancel.is_set():
                    self.events.put((generation, png, ""))
            except Cancelled:
                pass
            except Exception as exc:
                if not cancel.is_set():
                    self.events.put((generation, None, str(exc)))
        threading.Thread(target=load, daemon=True).start()

    def poll(self):
        if self.closed:
            return
        try:
            while True:
                generation, png, error = self.events.get_nowait()
                if generation != self.generation:
                    continue
                try:
                    if error:
                        raise ValueError(error)
                    with Image.open(io.BytesIO(png)) as image:
                        self.image = image.convert("RGB")
                    self.apply_button.configure(state="normal")
                    self.render()
                except (OSError, ValueError) as exc:
                    self.note.set("Kontrollbild konnte nicht geladen werden: " + str(exc).splitlines()[0][:180])
        except queue.Empty:
            pass
        self.timer = self.dialog.after(50, self.poll)

    def geometry(self):
        return frame_geometry(self.video.width, self.video.height,
                              replace(self.framing, position=self.position))

    def render(self):
        self.canvas.delete("all")
        self.display_box = None
        if self.image is None:
            self.photo = None
            return
        geometry = self.geometry()
        width, height = self.video.width, self.video.height
        ratio = min(max(1, self.canvas.winfo_width() - 16) / width,
                    max(1, self.canvas.winfo_height() - 16) / height)
        shown_w, shown_h = max(1, round(width * ratio)), max(1, round(height * ratio))
        shown = self.image.resize((shown_w, shown_h), Image.Resampling.LANCZOS)
        crop_w, crop_h, x, y = geometry.crop or (width, height, 0, 0)
        sx, sy = shown_w / width, shown_h / height
        box = (round(x * sx), round(y * sy), round((x + crop_w) * sx), round((y + crop_h) * sy))
        display = ImageEnhance.Brightness(shown).enhance(0.35)
        display.paste(shown.crop(box), box[:2])
        self.photo = ImageTk.PhotoImage(display, master=self.canvas)
        left = (self.canvas.winfo_width() - shown_w) // 2
        top = (self.canvas.winfo_height() - shown_h) // 2
        self.canvas.create_image(left, top, image=self.photo, anchor="nw")
        self.canvas.create_rectangle(left + box[0], top + box[1], left + box[2], top + box[3],
                                     outline=GOLD_LIGHT, width=2)
        self.display_box = (left, top, sx, sy)
        self.note.set(f"Ausschnitt: {crop_w} × {crop_h} px · Rahmen mit der Maus verschieben")

    def begin_drag(self, event):
        if self.display_box is None:
            return
        self.time_entry.selection_clear()
        self.canvas.focus_set()
        left, top, sx, sy = self.display_box
        crop_w, crop_h, x, y = self.geometry().crop or (self.video.width, self.video.height, 0, 0)
        if left + x * sx <= event.x <= left + (x + crop_w) * sx and top + y * sy <= event.y <= top + (y + crop_h) * sy:
            self.drag = (event.x, event.y, x, y)

    def drag_to(self, event):
        if self.drag is None or self.display_box is None:
            return
        _, _, sx, sy = self.display_box
        mouse_x, mouse_y, x, y = self.drag
        geometry = self.geometry()
        room_x, room_y = self.video.width - geometry.width, self.video.height - geometry.height
        self.position = (
            min(1, max(0, (x + (event.x - mouse_x) / sx) / room_x)) if room_x else 0.5,
            min(1, max(0, (y + (event.y - mouse_y) / sy) / room_y)) if room_y else 0.5,
        )
        self.render()

    def center(self):
        self.position = (0.5, 0.5)
        self.drag = None
        self.render()

    def apply(self):
        if self.image is not None:
            self.on_apply(self.position)
            self.close()

    def destroyed(self, event):
        if event.widget is self.dialog and not self.closed:
            self.close(destroy=False)

    def close(self, destroy=True):
        if self.closed:
            return
        self.closed = True
        self.cancel.set()
        if self.timer is not None:
            self.dialog.after_cancel(self.timer)
            self.timer = None
        self.on_close()
        if destroy:
            self.dialog.grab_release()
            self.dialog.destroy()
