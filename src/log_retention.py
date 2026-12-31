def expire_logs(folder):
    """Remove only this application's stale diagnostics, never follow links."""
    import re
    import time
    try:
        if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
            return
        cutoff = time.time() - 86400
        for path in folder.iterdir():
            try:
                if not re.fullmatch('(?:Start|Export-[0-9]{8}-[0-9]{6}-[0-9]{6})\\.log', path.name):
                    continue
                if path.is_file() and not path.is_symlink() and path.stat().st_mtime < cutoff:
                    with path.open('rb') as stream:
                        header = stream.readline(4096)
                    if not ((path.name == 'Start.log' and header.startswith(b'Traceback (most recent call last):')) or
                            (path.name.startswith('Export-') and re.match(rb'^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8},[0-9]{3} (DEBUG|INFO|WARNING|ERROR|CRITICAL) ', header))):
                        continue
                    path.unlink()
            except OSError:
                continue
    except OSError:
        # Cleanup must not prevent startup on read-only or disconnected storage.
        return
