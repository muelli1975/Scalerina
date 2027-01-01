"""Optional crop selection using TransCora's still-frame timeline controls."""
import ui_standard as ui
from dialog_buttons import DialogButton
from dataclasses import replace
import io
import queue
import threading
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageEnhance, ImageTk

from engine import Cancelled, preview_frame
from framing import drag_crop, frame_geometry
from language import DisplayText, static_labels, translate
from theme import APP_BG, GOLD_LIGHT, MUTED, SECONDARY_BG
from timeline import Timeline
from titlebar import restyle_tk_titlebar


class CropPreview:
    def __init__(self, parent, source, video, framing, start, duration, on_apply, on_close,
                 parse_time, format_time):
        self.source, self.video, self.framing = source, video, framing
        self.crop = framing.crop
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
        self.dialog.attributes("-alpha", 0)
        from titlebar import set_program_icon
        set_program_icon(self.dialog)
        self.dialog.geometry("820x620")
        self.dialog.minsize(600, 440)
        self.dialog.transient(parent)
        self.dialog.protocol("WM_DELETE_WINDOW", self.close)
        self.dialog.bind("<Escape>", lambda _event: self.close())
        self.dialog.bind("<Destroy>", self.destroyed, add="+")
        self.dialog.bind("<Button-1>", self.leave_field, add="+")

        body = ttk.Frame(self.dialog, padding=ui.INSET)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)
        clock = ttk.Frame(body)
        clock.grid(row=0, column=0, sticky="ew")
        ttk.Label(clock, text="Zeitposition").pack(side="left")
        self.time_var = tk.StringVar(value=format_time(start))
        self.displayed_time = self.time_var.get()
        self.time_entry = ttk.Entry(clock, textvariable=self.time_var, width=15, exportselection=False)
        self.time_entry.pack(side="left", padx=ui.GAP_CONTROL)
        self.time_entry.bind("<Return>", lambda _event: self.request())
        self.time_entry.bind("<FocusOut>", lambda _event: self.time_entry.selection_clear())
        end_label = format_time(self.end) if self.end is not None else "Dauer unbekannt"
        self.end_label = end_label
        self.end_widget = ttk.Label(clock, foreground=MUTED)
        self.end_widget.pack(side="left")
        last = max(start, self.end - 1 / float(video.fps)) if self.end is not None else start
        self.timeline = Timeline(body, from_=start, to=last, command=self.position_changed,
                                 state="normal" if last > start else "disabled")
        self.timeline.grid(row=1, column=0, sticky="ew", pady=(ui.GAP_CONTROL, ui.GAP_CONTROL))
        self.timeline.bind("<ButtonRelease-1>", self.timeline_released, add="+")
        self.timeline.bind("<KeyRelease>", self.timeline_released, add="+")
        self.canvas = tk.Canvas(body, background=SECONDARY_BG, highlightthickness=0, borderwidth=0)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _event: self.render())
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<ButtonPress-1>", self.begin_drag)
        self.canvas.bind("<B1-Motion>", self.drag_to)
        self.canvas.bind("<ButtonRelease-1>", lambda _event: setattr(self, "drag", None))
        self.note = DisplayText(value="Kontrollbild wird geladen …")
        ttk.Label(body, textvariable=self.note, foreground=MUTED, wraplength=760).grid(
            row=3, column=0, sticky="w", pady=(ui.GAP_CONTROL, 0))
        ttk.Label(body, text="Ein fester Ausschnitt gilt für das gesamte Video.", foreground=MUTED).grid(
            row=4, column=0, sticky="w", pady=(ui.GAP_LABEL, 0))
        actions = ttk.Frame(body)
        actions.grid(row=5, column=0, sticky="ew", pady=(ui.INSET, 0))
        DialogButton(actions, text="Zentrieren", command=self.center).pack(side="left")
        DialogButton(actions, text="Zurücksetzen", command=self.reset).pack(side="left", padx=ui.GAP_CONTROL)
        self.apply_button = DialogButton(actions, text="Übernehmen", command=self.apply,
                                       style="Primary.TButton", state="disabled")
        self.apply_button.pack(side="right")
        DialogButton(actions, text="Abbrechen", command=self.close).pack(side="right", padx=(0, ui.GAP_CONTROL))
        self.static_labels = static_labels(body)
        self.refresh_language()
        self.dialog.update_idletasks()
        ui.place_dialog(self.dialog, 'crop', (820, 620))
        restyle_tk_titlebar(self.dialog)
        self.dialog.attributes("-alpha", 1)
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
        width, height = self.video.width, self.video.height
        geometry = frame_geometry(width, height, replace(self.framing, crop=self.crop))
        return (geometry and geometry.crop) or (width, height, 0, 0)

    def render(self):
        self.canvas.delete("all")
        self.display_box = None
        if self.image is None:
            self.photo = None
            return
        width, height = self.video.width, self.video.height
        ratio = min(max(1, self.canvas.winfo_width() - 16) / width,
                    max(1, self.canvas.winfo_height() - 16) / height)
        shown_w, shown_h = max(1, round(width * ratio)), max(1, round(height * ratio))
        shown = self.image.resize((shown_w, shown_h), Image.Resampling.LANCZOS)
        crop_w, crop_h, x, y = self.geometry()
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
        x0, y0, x1, y1 = left + box[0], top + box[1], left + box[2], top + box[3]
        self.handles = {v + h: (cx, cy)
                        for v, cy in (("n", y0), ("", (y0+y1)/2), ("s", y1))
                        for h, cx in (("w", x0), ("", (x0+x1)/2), ("e", x1)) if v or h}
        for cx, cy in self.handles.values():
            self.canvas.create_rectangle(cx-3, cy-3, cx+3, cy+3, fill=GOLD_LIGHT, outline=SECONDARY_BG)
        self.note.set(f"Ausschnitt: {crop_w} × {crop_h} px · Griffe ziehen, um die Größe zu ändern. Innen ziehen, um den Rahmen zu verschieben.")

    def hit_test(self, event):
        if self.display_box is None:
            return None
        handle = min(self.handles, key=lambda h: (self.handles[h][0]-event.x)**2 + (self.handles[h][1]-event.y)**2)
        cx, cy = self.handles[handle]
        if max(abs(cx-event.x), abs(cy-event.y)) <= 8:
            return handle
        left, top = self.handles["nw"]
        right, bottom = self.handles["se"]
        if left <= event.x <= right and top <= event.y <= bottom:
            return "move"
        return None

    def hover(self, event):
        cursors = {"move": "fleur", "n": "sb_v_double_arrow", "s": "sb_v_double_arrow",
                   "w": "sb_h_double_arrow", "e": "sb_h_double_arrow"}
        handle = self.hit_test(event)
        self.canvas.configure(cursor=cursors.get(handle, "crosshair" if handle else ""))

    def begin_drag(self, event):
        handle = self.hit_test(event)
        if handle:
            self.time_entry.selection_clear()
            self.canvas.focus_set()
            self.drag = (handle, event.x, event.y, self.geometry())

    def drag_to(self, event):
        if self.drag is None or self.display_box is None:
            return
        handle, mouse_x, mouse_y, rect = self.drag
        _, _, sx, sy = self.display_box
        self.crop = drag_crop(rect, handle, (event.x-mouse_x)/sx, (event.y-mouse_y)/sy,
                              self.video.width, self.video.height, self.framing.ratio)
        self.render()

    def center(self):
        w, h, _, _ = self.geometry()
        self.crop = (w, h, 2 * round((self.video.width-w)/4), 2 * round((self.video.height-h)/4))
        self.drag = None
        self.render()

    def reset(self):
        self.framing = replace(self.framing, position=(0.5, 0.5))
        self.crop = self.drag = None
        self.render()

    def apply(self):
        if self.image is not None:
            rect = self.geometry()
            full = (self.video.width, self.video.height, 0, 0)
            self.on_apply(rect if rect != full else None)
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
