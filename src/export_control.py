"""Pause an export at a worker checkpoint and suspend its external processes."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from threading import Event
import time

import psutil


paused_time = ContextVar("paused_export_time", default=0.0)


class ExportControl(Event):
    def __init__(self, notify):
        super().__init__()
        self.notify = notify
        self.running = Event()
        self.running.set()
        self.processes = set()
        self.saving = Event()
        self.save_marker = None

    def reset_for_job(self):
        self.clear()
        self.saving.clear()
        self.running.set()

    def save_and_close(self):
        self.saving.set()
        self.running.set()

    @contextmanager
    def save_window(self, marker):
        self.save_marker = marker
        try:
            yield
        finally:
            self.save_marker = None

    def pause(self):
        self.running.clear()

    def resume(self):
        self.running.set()

    def set(self):
        super().set()
        self.running.set()

    def signal_save(self):
        if self.saving.is_set():
            if self.save_marker is None:
                self.set()
            elif not self.save_marker.exists():
                self.save_marker.touch()

    def checkpoint(self):
        self.signal_save()
        if self.is_set() or self.running.is_set():
            return
        suspended = []
        started = time.monotonic()
        try:
            try:
                for process in tuple(self.processes):
                    if process.poll() is None:
                        try:
                            self.suspend(psutil.Process(process.pid), suspended)
                        except psutil.NoSuchProcess:
                            pass
            except psutil.AccessDenied:
                self.running.set()
                self.notify("pause_failed")
                return
            self.notify("paused")
            self.running.wait()
        finally:
            for process in reversed(suspended):
                try:
                    process.resume()
                except psutil.NoSuchProcess:
                    pass
            paused_time.set(paused_time.get() + time.monotonic() - started)
        self.signal_save()
        if not self.is_set() and not self.saving.is_set():
            self.notify("resumed")

    @staticmethod
    def suspend(process, suspended):
        if process in suspended:
            return
        try:
            process.suspend()
            suspended.append(process)
            for child in process.children():
                ExportControl.suspend(child, suspended)
        except psutil.NoSuchProcess:
            pass


@contextmanager
def track_process(control, process):
    if isinstance(control, ExportControl):
        control.processes.add(process)
        try:
            yield process
        finally:
            control.processes.discard(process)
    else:
        yield process


def stop_process(process):
    stopped_children = []
    if process.poll() is None:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            children = []
        for child in reversed(children):
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            stopped_children.append(child)
        process.kill()
    process.wait()
    # Windows releases inherited log and temporary-file handles when each child exits.
    if os.name == "nt" and stopped_children:
        psutil.wait_procs(stopped_children, timeout=3)
