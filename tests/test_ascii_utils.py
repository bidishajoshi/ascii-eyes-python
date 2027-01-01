import os
import tempfile
import unittest

import cv2
import numpy as np

from ascii_utils import (
    build_bgr_glyph_bank,
    compute_grid_rows,
    detect_vertical_crop,
    ease_out_cubic,
    generate_intro_particles,
    image_to_ascii_grid,
    load_mono_font,
    load_video_frames,
    normalize_contrast,
    render_ascii_bgr_frame,
    render_particles_frame,
    resolve_video_path,
    validate_percentiles,
)
from photo_to_eyes import blink_curve, build_edge_vignette, detect_eye_centers


class AsciiUtilsTests(unittest.TestCase):
    def _write_synthetic_video(self, path, height=120, width=160, frames=4):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (width, height))
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            # Active bright band in middle rows [25..95] with black bars above/below
            img[25:95, 20:140] = 60 + idx * 45
            writer.write(img)
        writer.release()

    def test_detect_vertical_crop_and_load_frames(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "sample.mp4")
            self._write_synthetic_video(vid_path)

            y1, y2 = detect_vertical_crop(vid_path)
            self.assertGreaterEqual(y1, 20)
            self.assertLessEqual(y2, 100)

            chars = " .:-=+*#%@"
            frames, rows, fps = load_video_frames(vid_path, 40, 8, 12, chars, (y1, y2), True)
            self.assertEqual(len(frames), 4)
            self.assertGreater(rows, 0)
            self.assertAlmostEqual(fps, 24.0, delta=0.5)
            self.assertEqual(frames[0].shape, (rows, 40))
            self.assertGreaterEqual(int(frames[0].min()), 0)
            self.assertLessEqual(int(frames[-1].max()), len(chars) - 1)

    def test_load_mono_font_returns_font(self):
        font = load_mono_font(12)
        self.assertIsNotNone(font)

    def test_blink_curve_bounds(self):
        self.assertEqual(blink_curve(0.0), 0.0)
        self.assertAlmostEqual(blink_curve(3.37), 1.0, places=3)
        self.assertEqual(blink_curve(5.0), 0.0)

    def test_edge_vignette_shape_and_range(self):
        vig = build_edge_vignette(100, 60)
        self.assertEqual(vig.shape, (60, 100, 1))
        self.assertEqual(float(vig[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(vig[30, 50, 0]), 1.0, places=4)

    def test_glyph_bank_and_vectorized_render(self):
        font = load_mono_font(12)
        chars = " .#"
        bank = build_bgr_glyph_bank(chars, font, 8, 12)
        self.assertEqual(bank.shape, (3, 12, 8, 3))
        grid = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int32)
        rendered = bank[grid].transpose(0, 2, 1, 3, 4).reshape(24, 24, 3)
        self.assertEqual(rendered.shape, (24, 24, 3))

    def test_generate_intro_particles_skips_empty_cells(self):
        grid = np.array([[0, 2], [1, 0]], dtype=np.int32)
        particles = generate_intro_particles(grid, 2, 2, 8, 12, 100, 100, offset_x=10, offset_y=5, seed=42)
        self.assertEqual(len(particles), 2)
        targets = {(p[2], p[3], p[4]) for p in particles}
        self.assertEqual(targets, {(18, 5, 2), (10, 17, 1)})

    def test_resolve_video_path_prefers_explicit_path(self):
        self.assertEqual(resolve_video_path("custom.mp4"), "custom.mp4")

    def test_detect_eye_centers_returns_none_on_blank(self):
        blank = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertIsNone(detect_eye_centers(blank))


    def test_compute_grid_rows_and_validation(self):
        self.assertGreaterEqual(compute_grid_rows(400, 800, 100, 8, 12), 1)
        with self.assertRaises(ValueError):
            compute_grid_rows(0, 100, 50, 8, 12)
        with self.assertRaises(ValueError):
            image_to_ascii_grid(np.zeros((0, 0), dtype=np.uint8), 10, 8, 12, " .@")

    def test_render_particles_and_bgr_frame(self):
        font = load_mono_font(12)
        bank = build_bgr_glyph_bank(" .#", font, 8, 12)
        grid = np.array([[0, 2], [1, 2]], dtype=np.int32)
        particles = generate_intro_particles(grid, 2, 2, 8, 12, 32, 32, seed=1)
        p_frame = render_particles_frame(particles, bank, 32, 32, 8, 12, 1.0)
        self.assertEqual(p_frame.shape, (32, 32, 3))
        b_frame = render_ascii_bgr_frame(grid, bank, 8, 12)
        self.assertEqual(b_frame.shape, (24, 16, 3))

    def test_image_to_ascii_grid_invert(self):
        grad = np.tile(np.linspace(0, 255, 20, dtype=np.uint8), (10, 1))
        normal = image_to_ascii_grid(grad, 10, 8, 12, " .#", invert=False)
        inverted = image_to_ascii_grid(grad, 10, 8, 12, " .#", invert=True)
        self.assertLess(int(normal[0, 0]), int(normal[0, -1]))
        self.assertGreater(int(inverted[0, 0]), int(inverted[0, -1]))


    def test_normalize_contrast_gamma_and_percentiles(self):
        vals = np.array([0.0, 50.0, 100.0], dtype=np.float32)
        out = normalize_contrast(vals, 0.0, 100.0, gamma=2.0)
        self.assertAlmostEqual(float(out[1]), 0.25, places=4)
        with self.assertRaises(ValueError):
            normalize_contrast(vals, 0.0, 100.0, gamma=0.0)
        with self.assertRaises(ValueError):
            validate_percentiles(95.0, 5.0)

    def test_ease_out_cubic_clamps_range(self):
        self.assertEqual(ease_out_cubic(-1.0), 0.0)
        self.assertEqual(ease_out_cubic(2.0), 1.0)
        self.assertAlmostEqual(ease_out_cubic(0.5), 0.875, places=4)


if __name__ == "__main__":
    unittest.main()
