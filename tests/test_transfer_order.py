from pathlib import Path
import sys
import tempfile
from threading import Event
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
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


if __name__ == '__main__':
    unittest.main()
