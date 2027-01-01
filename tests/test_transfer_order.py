from pathlib import Path
import sys
import tempfile
from threading import Event
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/scalerina'))
import setup_backend as setup


class Transfers(unittest.TestCase):
    def test_existing_weight_checked_during_first_approved_transfer(self):
        started, checking = Event(), Event()
        cancel = Event()
        def verify(*args):
            checking.set()
            self.assertTrue(started.wait(5))
            return True
        def fetch(*args):
            started.set()
            self.assertTrue(checking.wait(5))
        with tempfile.TemporaryDirectory() as temp:
            local, remote = (Path(temp)/name for name in ('local.pth','missing.pth'))
            local.write_bytes(b'a')
            if hasattr(setup, 'materialize_models'):
                existing = SimpleNamespace(path=local, ready=verify)
                missing = SimpleNamespace(path=remote, fetch=fetch)
                plan = setup.SetupPlan({'test': [missing]}, {})
                with patch.object(setup, 'model_files', return_value=(existing,missing)):
                    setup.materialize_models(('test',),plan,cancel,lambda *_:None,self.fail)
            else:
                files = [('url', local, 'digest',1),('url',remote,'digest',2)]
                approved = []
                def consent(rows):
                    self.assertFalse(started.is_set())
                    approved.extend(rows)
                    return True
                with (patch.object(setup,'flashvsr_files',return_value=files),
                      patch.object(setup,'hash_matches',side_effect=verify),
                      patch.object(setup,'download',side_effect=fetch),
                      patch.object(setup,'install_flashvsr_turbo'),
                      patch.object(setup,'flashvsr_runtime_ready',return_value=True),
                      patch.object(setup,'shared_runtime_ready',return_value=True),
                      patch.object(setup,'install_flashvsr_runtime')):
                    setup.provision([setup.FLASHVSR_TURBO],cancel,lambda *_:None,approve_downloads=consent)
                    self.assertEqual(approved,[('FlashVSR+ Turbo · missing.pth',2)])
        self.assertTrue(started.is_set() and checking.is_set())


    def test_progress_geometry(self):
        from tkinter import ttk
        from preload_models import ModelDownloads
        from language import set_language
        root = tk.Tk()
        try:
            for locale in ('de', 'en'):
                set_language(locale)
                for scale in (1, 1.5):
                    root.tk.call('tk','scaling', scale*96/72)
                    app = SimpleNamespace(root=root, closing=False, busy=False, language=locale,
                                          device=tk.StringVar(root,value='CPU'), update_download_controls=lambda:None)
                    option = SimpleNamespace(models_ready=False,plan=setup.SetupPlan({'test':[1]}, {}))
                    downloads = ModelDownloads(app)
                    with patch('preload_models.choose',return_value={'test':option}), patch('preload_models.Thread'):
                        downloads.open()
                    positions = []
                    for text in ('short.bin', 'Modellkomponente_'*18+'.safetensors', 'short.bin'):
                        downloads.progress(1,2,text+' · 50 %')
                        root.update()
                        positions.append((downloads.window.winfo_width(),downloads.window.winfo_height(),
                                          downloads.stop.winfo_rootx(),downloads.stop.winfo_rooty()))
                        self.assertEqual(downloads.label.full_text,text)
                    self.assertEqual(positions, [positions[0]]*3)
                    downloads.ask([('extra.bin',123)],None)
                    root.update()
                    self.assertLess(downloads.stop.winfo_rootx(), downloads.accept.winfo_rootx())
                    downloads.dismiss()
                    self.assertFalse(downloads.cancel.is_set())
                    downloads.abort()
                    self.assertTrue(downloads.cancel.is_set())
                    downloads.window.destroy()
        finally:
            root.destroy()


if __name__ == '__main__':
    unittest.main()
