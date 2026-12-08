"""A per-video process session, independent of durable encoded checkpoints."""
from contextlib import ExitStack
import json
from collections import deque
from pathlib import Path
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

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def start(self, command, options):
        self.command = tuple(map(str, command))
        log_path = self.work / "persistent-worker.log"
        log = self.stack.enter_context(log_path.open("wb"))
        self.progress = self.stack.enter_context(log_path.open("rb"))
        self.process = self.stack.enter_context(subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
            creationflags=self.creationflags, **options))
        self.stack.enter_context(self.track_process(self.cancel, self.process))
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
            exited = self.process.poll() is not None
            while line := self.progress.readline():
                if not exited and not line.endswith(b"\n"):
                    self.progress.seek(-len(line), 1)
                    break
                line = line.rstrip(b"\r\n")
                if line.startswith(b"scalerina_request_done="):
                    self.check_cancel(self.cancel)
                    return int(line.split(b"=", 1)[1])
                diagnostic.append(line)
                on_line(line)
            if exited:
                raise WorkerError("Model worker failed: " +
                                   b"\n".join(diagnostic).decode("utf-8", "replace")[-2000:])
            self.cancel.wait(0.1)


def serve_requests(handler):
    import sys
    for line in sys.stdin.buffer:
        payload = json.loads(line)
        count = handler(payload)
        print(f"\nscalerina_request_done={int(count)}", flush=True)
