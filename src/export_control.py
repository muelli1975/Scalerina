"""Pause an export at a worker checkpoint and suspend its external processes."""
from contextlib import contextmanager
from contextvars import ContextVar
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

    def pause(self):
        self.running.clear()

    def resume(self):
        self.running.set()

    def set(self):
        super().set()
        self.running.set()

    def checkpoint(self):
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
        if not self.is_set():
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


def kill_children(pid):
    try:
        children = psutil.Process(pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return
    for child in reversed(children):
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
