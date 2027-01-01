import os
import tempfile
import unittest

import cv2
import numpy as np

from ascii_utils import image_to_ascii_grid, render_ascii_text, validate_ascii_chars
from export_ascii_art import export_batch_frames, export_snapshot, parse_args as parse_export_args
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

        r_args = parse_render_args(
            ["--cols", "100", "--intro-duration", "1.5", "--no-crop", "--quiet", "--theme", "emerald", "--preset", "square"]
        )
        self.assertEqual(r_args.cols, 100)
        self.assertAlmostEqual(r_args.intro_duration, 1.5)
        self.assertTrue(r_args.no_crop)
        self.assertTrue(r_args.quiet)
        self.assertEqual(r_args.theme, "emerald")
        self.assertEqual(r_args.preset, "square")

    def test_export_snapshot_html_and_theme(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src_img = os.path.join(tmpdir, "src.png")
            html_out = os.path.join(tmpdir, "out.html")
            sample = np.full((40, 80), 180, dtype=np.uint8)
            cv2.imwrite(src_img, sample)
            export_snapshot(src_img, html_out=html_out, cols=20, theme="ice", invert=True)
            self.assertTrue(os.path.exists(html_out))
            with open(html_out, "r", encoding="utf-8") as handle:
                content = handle.read()
            self.assertIn("<pre", content)
            self.assertIn("#afe6ff", content)


    def test_export_batch_frames_and_new_cli_flags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = os.path.join(tmpdir, "clip.mp4")
            writer = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (80, 60))
            for i in range(4):
                writer.write(np.full((60, 80, 3), 40 + i * 50, dtype=np.uint8))
            writer.release()
            out_dir = os.path.join(tmpdir, "snaps")
            export_batch_frames(vid, [0, 2], out_dir, cols=20, theme="matrix", gamma=1.1)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "frame_0000.txt")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "frame_0002.png")))
        e_args = parse_export_args(["clip.mp4", "--time", "1.5", "--gamma", "1.2", "--batch-frames", "0", "3"])
        self.assertAlmostEqual(e_args.time, 1.5)
        self.assertAlmostEqual(e_args.gamma, 1.2)
        self.assertEqual(e_args.batch_frames, [0, 3])


if __name__ == "__main__":
    unittest.main()
