"""Exercise real retention in a disposable tree without opening a GUI."""
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src/scalerina'))
from log_retention import expire_logs


class LogRetention(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / 'logs'
        self.folder.mkdir()
        self.old = self.folder / 'Export-20260101-123456-111111.log'
        self.content = b'2026-01-01 12:34:56,000 INFO File 1'
        self.now = time.time()

    def age(self, path, hours=25):
        stamp = self.now - hours * 3600
        os.utime(path, (stamp, stamp))

    def test_expire_only_own_stale_files(self):
        self.old.write_bytes(self.content)
        self.age(self.old, 23)
        expire_logs(self.folder)
        self.assertEqual(self.old.read_bytes(), self.content)
        self.age(self.old)
        keep = ['jobs.jsonl', 'application.lock', 'paused-export.json',
                'notes.log', 'project.sfin', 'latest_run.json', 'settings.json']
        for name in keep:
            path = self.folder / name
            path.write_bytes(b'preserve')
            self.age(path)
        expire_logs(self.folder)
        self.assertFalse(self.old.exists())
        for name in keep:
            self.assertEqual((self.folder / name).read_bytes(), b'preserve')

    def test_unavailable_file_is_nonfatal(self):
        self.old.write_bytes(self.content)
        self.age(self.old)
        with patch.object(Path, 'unlink', side_effect=PermissionError()):
            expire_logs(self.folder)
        self.assertEqual(self.old.read_bytes(), self.content)

    def test_symlinks_are_excluded(self):
        other = self.root / 'other'
        other.mkdir()
        target = other / self.old.name
        target.write_bytes(self.content)
        self.age(target)
        alias = self.root / 'alias'
        try:
            self.old.symlink_to(target)
            alias.symlink_to(other, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        expire_logs(self.folder)
        expire_logs(alias)
        self.assertTrue(self.old.is_symlink())
        self.assertEqual(target.read_bytes(), self.content)

    def test_count_limit_does_not_remove_unrelated_or_active_files(self):
        from log_retention import prune_run_logs
        self.old.write_bytes(b'other program')
        legacy = self.folder / "ComfyUI-20260101-000000-111111.log"
        legacy.write_bytes(b'unrelated data')
        active = "20260101-000000-222222"
        current = self.folder / f'Export-{active}.log'
        current.write_bytes(self.content)
        previous = []
        for i in range(13):
            candidate = self.folder / f'Export-20260101-133000-{i:06}.log'
            candidate.write_bytes(self.content)
            previous.append(candidate)
        prune_run_logs(self.folder, active)
        self.assertEqual(self.old.read_bytes(), b'other program')
        self.assertEqual(legacy.read_bytes(), b'unrelated data')
        self.assertEqual(current.read_bytes(), self.content)
        self.assertEqual([p for p in previous if p.exists()], previous[-9:])

    def test_name_without_matching_contents_is_not_enough(self):
        self.old.write_bytes(b'not an application log')
        self.age(self.old)
        expire_logs(self.folder)
        self.assertTrue(self.old.is_file())


if __name__ == '__main__':
    unittest.main()
