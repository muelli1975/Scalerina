"""Additional Windows checks on the mapped CustomTkinter preview only."""
from pathlib import Path


def prepare():
    path = Path('tests/release_smoke.py')
    code = path.read_text('utf-8')
    changes = [
        ('            verify_preload(root, app)', '''            root.update()
            wait(root, lambda: app.download_button.winfo_viewable())
            verify_preload(root, app)'''),
        ('        assert app.download_button.winfo_rootx()', '''        root.update()
        button = app.download_button
        assert device.winfo_viewable() and button.winfo_viewable()
        print("Device and downloads", [(w.winfo_geometry(), w.winfo_rootx())
                                      for w in (device, button)], flush=True)
        assert device.winfo_width() > 1 and button.winfo_width() > 1
        assert button.winfo_x() >= device.winfo_x() + device.winfo_width()
        assert app.download_button.winfo_rootx()'''),
        ('                assert app.busy and str(app.completion_selector.cget("state")) == "readonly"',
         '''                # An option menu has no entry field, even when enabled.
                from customtkinter import CTkOptionMenu
                assert isinstance(app.completion_selector, CTkOptionMenu)
                assert app.busy and str(app.completion_selector.cget("state")) == "normal"'''),
    ]
    for old, new in changes:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    path.write_text(code, encoding='utf-8')
