import re


_EXPORT_NAME = re.compile(r"Export-([0-9]{8}-[0-9]{6}-[0-9]{6})\.log")
_EXPORT_RECORD = re.compile(rb"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8},[0-9]{3} (DEBUG|INFO|WARNING|ERROR|CRITICAL) ")


def export_run_id(path):
    """Never infer ownership from a date or an old backend filename alone."""
    match = _EXPORT_NAME.fullmatch(path.name)
    if match is None:
        return None
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open('rb') as stream:
            return match[1] if _EXPORT_RECORD.match(stream.readline(4096)) else None
    except OSError:
        return None


def prune_run_logs(folder, active_run):
    if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
        return
    previous = sorted(path for path in folder.iterdir()
                      if (run := export_run_id(path)) and run != active_run)
    for path in previous[:-9]:
        path.unlink(missing_ok=True)


def expire_logs(folder):
    """Remove only this application's stale diagnostics, never follow links."""
    import time
    try:
        if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
            return
        cutoff = time.time() - 86400
        for path in folder.iterdir():
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_mtime >= cutoff:
                    continue
                if path.name == "Start.log":
                    with path.open('rb') as stream:
                        if not stream.readline(4096).startswith(b'Traceback (most recent call last):'):
                            continue
                elif export_run_id(path) is None:
                    continue
                path.unlink()
            except OSError:
                continue
    except OSError:
        # Cleanup must not prevent startup on read-only or disconnected storage.
        return
