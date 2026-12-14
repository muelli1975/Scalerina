"""Model selection never reads weights. Provisioning still checks their hashes."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import preload_models as ui
import setup_backend as setup
from workflows import CPU_DEVICE, GPU_DEVICE


class PreloadSizes(unittest.TestCase):
    def test_license_links_cover_the_model_catalog(self):
        self.assertEqual(set(ui.LICENSES), set(ui.MODEL_NOTICES) | set(ui.MODEL_PAGES))
        for filename in ui.MODEL_NOTICES.values():
            self.assertTrue((Path(__file__).resolve().parents[1] / 'licenses' / filename).is_file(), filename)

    def test_video_files(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'weights'
            path.write_bytes(b'wrong')
            file = setup.ModelFile('unused', path, sha256(b'right').hexdigest(), 5)
            cancel = Event()
            with (patch.object(setup, 'model_files', return_value=[file]),
                  patch.object(setup, 'runtime_downloads', return_value=())):
                with patch.object(Path, 'open', side_effect=AssertionError('Opened weights')):
                    self.assertTrue(ui.inspect_option('fastvr', GPU_DEVICE, cancel).models_ready)
                self.assertFalse(file.marker().exists())
                plan = setup.setup_plan(('fastvr',), GPU_DEVICE, cancel, lambda *_: None)
                self.assertEqual(plan.files['fastvr'], (file,))
                path.write_bytes(b'right')
                self.assertFalse(setup.setup_plan(('fastvr',), GPU_DEVICE, cancel, lambda *_: None).files['fastvr'])
                path.rename(path.with_suffix('.download'))
                self.assertFalse(ui.inspect_option('fastvr', GPU_DEVICE, cancel).models_ready)

    def test_bundled_second_pass(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'onnx').mkdir()
            key = next(iter(setup.ONNX_TWO_PASS_WEIGHTS))
            first, second = setup.ONNX_WEIGHTS[key], setup.ONNX_TWO_PASS_WEIGHTS[key]
            cancel = Event()
            def option():
                with patch.object(Path, 'open', side_effect=AssertionError('Opened weights')):
                    return ui.inspect_option(key, CPU_DEVICE, cancel).models_ready
            with (patch.object(ui, 'MODELS', root), patch.object(setup, 'MODELS', root),
                  patch.object(setup, 'ROOT', root)):
                with (root/'onnx'/first.path).open('wb') as stream:
                    stream.truncate(first.size)
                self.assertFalse(option())
                with (root/'onnx'/second.path).open('wb') as stream:
                    stream.truncate(second.size)
                    self.assertTrue(option())
                    stream.truncate(second.size-1)
                self.assertFalse(option())
                with self.assertRaises(setup.JobError):
                    setup.install_onnx_model(first, cancel, lambda *_: None)


if __name__ == '__main__':
    unittest.main()
