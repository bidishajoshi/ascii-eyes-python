import unittest

import numpy as np

from photo_to_eyes import build_edge_vignette, render_eyes_media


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


if __name__ == "__main__":
    unittest.main()
