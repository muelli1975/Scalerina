"""Measure the MP4 produced by the real Scalerina RGB writer, without inference."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

if __name__ != 'packaged_sdr':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/scalerina'))
from video_diffusion_worker import StreamingVideoWriter


class SDRWriterTest(unittest.TestCase):
    def test_mp4_display_levels_and_tags(self):
        if __name__ == 'packaged_sdr':
            from engine import tool
            ffmpeg, probe = tool('ffmpeg'), tool('ffprobe')
        else:
            ffmpeg, probe = shutil.which('ffmpeg'), shutil.which('ffprobe')
        if not (ffmpeg and probe):
            self.skipTest('Needs FFmpeg and ffprobe')
        gray = [(v, v, v) for v in (0, 16, 32, 64, 96, 128, 192, 255)]
        color = [(64, 96, 128), (160, 64, 96), (96, 160, 64), (64, 96, 160),
                 (192, 128, 64), (128, 64, 192), (64, 192, 128), (160, 160, 96)]
        rgb = b''.join(b''.join(bytes(t) * 32 for t in row) * 64 for row in (gray, color))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'tones.mp4'
            writer = StreamingVideoWriter(path, None, None, ffmpeg=ffmpeg, fps='30',
                                          width=256, height=128, quality='18')
            for _ in range(15):
                writer.write((256, 128), rgb)
            writer.close()
            info = subprocess.check_output([probe, '-v', 'error', '-of', 'json',
                                            '-show_streams', str(path)])
            stream = json.loads(info)['streams'][0]
            self.assertEqual(stream['color_range'], 'tv')
            for key in ('color_space', 'color_primaries', 'color_transfer'):
                self.assertEqual(stream[key], 'bt709', key)
            pixels = subprocess.check_output([ffmpeg, '-v', 'error', '-i', str(path),
                '-vf', 'scale=in_color_matrix=bt709:in_range=limited:out_range=full',
                '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
        frame = 256 * 128 * 3
        self.assertEqual(len(pixels), frame * 15)
        for t in (0, 7, 14):
            for i, patch in enumerate(gray + color):
                x0, y0 = (i % 8) * 32 + 8, (i // 8) * 64 + 24
                for c, expected in enumerate(patch):
                    mean = sum(pixels[t * frame + 3 * (y * 256 + x) + c]
                               for y in range(y0, y0 + 16) for x in range(x0, x0 + 16)) / 256
                    self.assertLessEqual(abs(mean - expected), 2.1 if i < 8 else 4.1,
                                         (t, patch, c, mean))


if __name__ == '__main__':
    unittest.main()
