"""Model selection never reads weights. Provisioning still checks their hashes."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/scalerina'))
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
            with (patch.dict(setup.METHODS, {'test_video': SimpleNamespace(name='Video')}),
                  patch.object(setup, 'model_files', return_value=[file]),
                  patch.object(setup, 'runtime_downloads', return_value=())):
                with patch.object(Path, 'open', side_effect=AssertionError('Opened weights')):
                    self.assertTrue(ui.inspect_option('test_video', GPU_DEVICE, cancel).models_ready)
                self.assertFalse(file.marker().exists())
                plan = setup.setup_plan(('test_video',), GPU_DEVICE, cancel, lambda *_: None)
                self.assertEqual(plan.files['test_video'], (file,))
                path.write_bytes(b'right')
                self.assertFalse(setup.setup_plan(('test_video',), GPU_DEVICE, cancel, lambda *_: None).files['test_video'])
                path.rename(path.with_suffix('.download'))
                self.assertFalse(ui.inspect_option('test_video', GPU_DEVICE, cancel).models_ready)

    def test_bundled_model_size(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'onnx').mkdir()
            key = next(iter(setup.ONNX_WEIGHTS))
            weight = setup.ONNX_WEIGHTS[key]
            cancel = Event()
            def option():
                with patch.object(Path, 'open', side_effect=AssertionError('Opened weights')):
                    return ui.inspect_option(key, CPU_DEVICE, cancel).models_ready
            with (patch.object(ui, 'MODELS', root), patch.object(setup, 'MODELS', root),
                  patch.object(setup, 'ROOT', root)):
                self.assertFalse(option())
                with (root/'onnx'/weight.path).open('wb') as stream:
                    stream.truncate(weight.size)
                    self.assertTrue(option())
                    stream.truncate(weight.size - 1)
                self.assertFalse(option())
                with self.assertRaises(setup.JobError):
                    setup.install_onnx_model(weight, cancel, lambda *_: None)


if __name__ == '__main__':
    unittest.main()
