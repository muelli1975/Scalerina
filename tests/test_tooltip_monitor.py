"""Placement of Scalerina's hints on Windows desktops with signed coordinates."""
import ctypes
from pathlib import Path
import sys
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/scalerina"))
from model_hints import DESCRIPTIONS, ModelHints, pointer_work_area, position_tooltip


class TooltipArea(unittest.TestCase):
    def setUp(self):
        self.window = w = Mock()
        w.tk.call.return_value = "win32"
        w.winfo_vrootx.return_value = w.winfo_vrooty.return_value = 0
        w.winfo_vrootwidth.return_value = 1920
        w.winfo_vrootheight.return_value = 1080
        w.winfo_reqwidth.return_value = 345
        w.winfo_reqheight.return_value = 95

    def test_signed_monitor_origins_and_taskbar(self):
        user = Mock()
        user.MonitorFromPoint.return_value = 7
        with patch.object(ctypes, "windll", SimpleNamespace(user32=user), create=True):
            for area in ((-1920, 0, 0, 1020), (0, -1080, 1920, -60),
                         (1920, 0, 3286, 708), (0, 0, 1920, 1020)):
                def read_area(handle, ptr):
                    self.assertEqual(handle.value, 7)
                    rect = ptr._obj.work
                    rect.left, rect.top, rect.right, rect.bottom = area
                    return True

                user.GetMonitorInfoW.side_effect = read_area
                x, y = area[2] - 1, area[3] - 1
                self.window.winfo_pointerxy.return_value = (x, y)
                position_tooltip(self.window)
                self.window.geometry.assert_called_with(f"+{x - 345 - 14}+{y - 95 - 18}")
                point = user.MonitorFromPoint.call_args.args[0]
                self.assertEqual((point.x, point.y), (x, y))

    def test_taskbar_at_any_edge_and_secondary_display(self):
        user = Mock()
        user.MonitorFromPoint.return_value = 7
        def work(handle, ptr):
            rect = ptr._obj.work
            rect.left, rect.top, rect.right, rect.bottom = -1870, 50, -50, 1020
            return 1
        user.GetMonitorInfoW.side_effect = work
        with patch.object(ctypes, 'windll', SimpleNamespace(user32=user), create=True):
            for point, target in [((-1920, 0), (-1856, 68)),
                                  ((-1, 1079), (-410, 906)),
                                  ((-800, 1079), (-786, 906)),
                                  ((-1, 400), (-410, 418))]:
                with self.subTest(point=point):
                    self.window.winfo_pointerxy.return_value = point
                    position_tooltip(self.window)
                    self.window.geometry.assert_called_with(f'+{target[0]}+{target[1]}')

    def test_original_tk_bounds_on_lookup_failure_or_other_platforms(self):
        user = Mock()
        user.MonitorFromPoint.return_value = 0
        with patch.object(ctypes, "windll", SimpleNamespace(user32=user), create=True):
            self.assertEqual(pointer_work_area(self.window, 20, 20), (0, 0, 1920, 1080))
            self.window.winfo_pointerxy.return_value = (-1000, 1500)
            position_tooltip(self.window)
            self.window.geometry.assert_called_with("+-986+1518")
            user.MonitorFromPoint.reset_mock()
            self.window.tk.call.return_value = "x11"
            self.assertEqual(pointer_work_area(self.window, 20, 20), (0, 0, 1920, 1080))
            user.MonitorFromPoint.assert_not_called()

    @unittest.skipUnless(sys.platform == "win32", "Native Tk and User32 required")
    def test_closed_field_gap_and_flip_at_the_taskbar(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.overrideredirect(True)
        root.geometry("480x120+20+20")
        root.update()
        left, top, right, bottom = pointer_work_area(root, 100, 100)
        control = tk.Label(root, text="Model")
        control.pack()
        hint = ModelHints(control, lambda: None, lambda: language)
        for above in (False, True):
            root.geometry(f"480x120+{left + 20}+{bottom - 125 if above else top + 20}")
            control.pack_configure(side="bottom" if above else "top")
            root.update()
            for dpi in (96, 120, 144):
                root.tk.call("tk", "scaling", dpi / 72)
                gap = round(6 * float(root.tk.call("tk", "scaling")) * .75)
                for language in ("de", "en"):
                    for key in DESCRIPTIONS:
                        with self.subTest(above=above, dpi=dpi, language=language, key=key):
                            hint.hide()
                            hint.at_field = True
                            hint.key = key
                            hint.show()
                            root.update()
                            win = hint.window
                            self.assertTrue(win.winfo_viewable())
                            x, y = win.winfo_rootx(), win.winfo_rooty()
                            self.assertTrue(left <= x < x + win.winfo_width() <= right)
                            self.assertTrue(top <= y < y + win.winfo_height() <= bottom)
                            cy = control.winfo_rooty()
                            expected = cy - gap - win.winfo_height() if above else cy + control.winfo_height() + gap
                            self.assertEqual(y, expected)
                            hint.hide()
        print("Native field hints checked:", 12 * len(DESCRIPTIONS))

    @unittest.skipUnless(sys.platform == "win32", "Native Tk and User32 required")
    def test_real_model_hints_in_both_languages(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.geometry("480x300+20+20")
        root.update()
        for language in ("de", "en"):
            control = tk.Label(root, text="Model")
            control.pack()
            hint = ModelHints(control, lambda: None, lambda: language)
            for key in DESCRIPTIONS:
                with self.subTest(key=key, language=language):
                    hint.key = key
                    hint.show()
                    root.update()
                    win = hint.window
                    self.assertTrue(win.winfo_viewable())
                    x, y = win.winfo_rootx(), win.winfo_rooty()
                    left, top, right, bottom = pointer_work_area(control, *control.winfo_pointerxy())
                    self.assertTrue(left <= x < x + win.winfo_width() <= right)
                    self.assertTrue(top <= y < y + win.winfo_height() <= bottom)
                    hint.hide()
                    self.assertFalse(win.winfo_exists())
            control.destroy()
        print("Native model hints checked:", 2 * len(DESCRIPTIONS))


if __name__ == "__main__":
    unittest.main()
