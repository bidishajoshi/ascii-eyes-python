import unittest

import numpy as np

from photo_to_eyes import blink_curve, build_edge_vignette, extract_straight_eyes, render_eyes_media


class PhotoToEyesTests(unittest.TestCase):
    def test_zero_vignette_strength_returns_ones(self):
        vig = build_edge_vignette(60, 30, strength=0.0)
        self.assertEqual(vig.shape, (30, 60, 1))
        self.assertTrue(np.all(vig == 1.0))

    def test_invalid_numeric_args_raise_value_error(self):
        with self.assertRaises(ValueError):
            render_eyes_media("missing.jpg", duration=0.0)
        with self.assertRaises(ValueError):
            render_eyes_media("missing.jpg", fps=-1.0)
        with self.assertRaises(ValueError):
            render_eyes_media("missing.jpg", scale=0.0)


    def test_custom_blink_times_and_extract_straight_eyes(self):
        self.assertAlmostEqual(blink_curve(1.12, blink_times=(1.0,)), 1.0, places=3)
        self.assertEqual(blink_curve(3.37, blink_times=(1.0,)), 0.0)
        img = np.full((500, 500, 3), 120, dtype=np.uint8)
        base, vig = extract_straight_eyes(
            img, (200.0, 250.0), (260.0, 240.0), out_w=200, out_h=100, contrast=1.5, sharpness=0.3
        )
        self.assertEqual(base.shape, (100, 200, 3))
        self.assertEqual(vig.shape, (100, 200, 1))


if __name__ == "__main__":
    unittest.main()
