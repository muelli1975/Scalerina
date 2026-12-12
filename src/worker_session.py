"""A per-video process session, independent of durable encoded checkpoints."""
from contextlib import ExitStack
import json
import os
from collections import deque
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import subprocess


class WorkerError(RuntimeError):
    pass


class WorkerSession:
    def __init__(self, work, cancel, check_cancel, track_process, stop_process, creationflags):
        self.work = Path(work)
        self.cancel = cancel
        self.check_cancel = check_cancel
        self.track_process = track_process
        self.stop_process = stop_process
        self.creationflags = creationflags
        self.stack = ExitStack()
        self.process = None
        self.command = None
        self.save_marker = self.work / "save-request"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def start(self, command, options):
        self.command = tuple(map(str, command))
        options["env"] = dict(options.get("env", os.environ), SCALERINA_SAVE_REQUEST=str(self.save_marker))
        log_path = self.work / "persistent-worker.log"
        log = self.stack.enter_context(log_path.open("wb"))
        self.lines = SimpleQueue()
        self.process = self.stack.enter_context(subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=self.creationflags, **options))
        self.stack.enter_context(self.track_process(self.cancel, self.process))

        def read_output():
            try:
                for line in self.process.stdout:
                    log.write(line)
                    self.lines.put(line.rstrip(b"\r\n"))
            finally:
                self.lines.put(None)

        reader = Thread(target=read_output, name="Scalerina model output", daemon=True)
        reader.start()
        self.stack.callback(reader.join)
        self.stack.callback(self.stop_process, self.process)

    def request(self, command, payload, on_line, **options):
        self.check_cancel(self.cancel)
        if self.process is None:
            self.start(command, options)
        if self.command != tuple(map(str, command)):
            raise WorkerError("The persistent model worker command changed within a video.")
        if self.process.poll() is not None:
            raise WorkerError("The persistent model worker exited unexpectedly.")
        self.process.stdin.write((json.dumps(payload, ensure_ascii=True) + "\n").encode("ascii"))
        self.process.stdin.flush()
        diagnostic = deque(maxlen=40)
        while True:
            self.check_cancel(self.cancel)
            try:
                line = self.lines.get(timeout=0.1)
            except Empty:
                continue
            if line is None:
                raise WorkerError("Model worker failed: " +
                                  b"\n".join(diagnostic).decode("utf-8", "replace")[-2000:])
            if line.startswith(b"scalerina_request_done="):
                self.check_cancel(self.cancel)
                return int(line.split(b"=", 1)[1])
            diagnostic.append(line)
            on_line(line)


def save_requested():
    marker = os.environ.get("SCALERINA_SAVE_REQUEST")
    return bool(marker and os.path.isfile(marker))


class SavedPrefix(Exception):
    def __init__(self, frames):
        super().__init__(f"Saved {frames} frames")
        self.frames = frames


def serve_requests(handler):
    import sys
    for line in sys.stdin.buffer:
        payload = json.loads(line)
        try:
            count = handler(payload)
        except SavedPrefix as saved:
            count = saved.frames
        print(f"\nscalerina_request_done={int(count)}", flush=True)
