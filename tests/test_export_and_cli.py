import os
import tempfile
import unittest

import cv2
import numpy as np

from ascii_utils import image_to_ascii_grid, render_ascii_text, validate_ascii_chars
from export_ascii_art import export_snapshot, parse_args as parse_export_args
from live_ascii_window import parse_args as parse_live_args
from make_ascii_video import parse_args as parse_render_args


class ExportAndCliTests(unittest.TestCase):
    def test_validate_ascii_chars_rejects_short_ramp(self):
        with self.assertRaises(ValueError):
            validate_ascii_chars("@")
        self.assertEqual(validate_ascii_chars(" .@"), " .@")

    def test_image_to_ascii_grid_and_text_render(self):
        grad = np.tile(np.linspace(0, 255, 40, dtype=np.uint8), (20, 1))
        chars = " .:#@"
        grid = image_to_ascii_grid(grad, cols=20, cell_w=8, cell_h=12, ascii_chars=chars)
        text = render_ascii_text(grid, chars)
        lines = text.splitlines()
        self.assertEqual(len(lines), grid.shape[0])
        self.assertEqual(len(lines[0]), 20)
        self.assertEqual(lines[0][0], " ")
        self.assertEqual(lines[0][-1], "@")

    def test_export_snapshot_creates_txt_and_png(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src_img = os.path.join(tmpdir, "src.png")
            txt_out = os.path.join(tmpdir, "out.txt")
            png_out = os.path.join(tmpdir, "out.png")

            sample = np.zeros((80, 160), dtype=np.uint8)
            sample[20:60, 40:120] = 220
            cv2.imwrite(src_img, sample)

            grid = export_snapshot(src_img, txt_out=txt_out, png_out=png_out, cols=40)
            self.assertTrue(os.path.exists(txt_out))
            self.assertTrue(os.path.exists(png_out))
            rendered = cv2.imread(png_out)
            self.assertEqual(rendered.shape, (grid.shape[0] * 12, 40 * 8, 3))

    def test_cli_parsers(self):
        e_args = parse_export_args(["eyes.png", "--cols", "80", "--png", "snap.png"])
        self.assertEqual(e_args.cols, 80)
        self.assertEqual(e_args.png, "snap.png")

        l_args = parse_live_args(["--video", "clip.mp4", "--no-audio"])
        self.assertEqual(l_args.video, "clip.mp4")
        self.assertTrue(l_args.no_audio)

        r_args = parse_render_args(["--cols", "100", "--intro-duration", "1.5", "--no-crop", "--quiet"])
        self.assertEqual(r_args.cols, 100)
        self.assertAlmostEqual(r_args.intro_duration, 1.5)
        self.assertTrue(r_args.no_crop)
        self.assertTrue(r_args.quiet)


if __name__ == "__main__":
    unittest.main()
