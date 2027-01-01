import unittest

from presets import (
    CANVAS_PRESETS,
    CHAR_RAMPS,
    COLOR_THEMES,
    get_canvas_preset,
    get_char_ramp,
    get_color_theme,
    list_presets,
)


class PresetsTests(unittest.TestCase):
    def test_char_ramps_have_minimum_length(self):
        for name, ramp in CHAR_RAMPS.items():
            self.assertGreaterEqual(len(ramp), 2, msg=name)
            self.assertEqual(get_char_ramp(name), ramp)

    def test_color_themes_return_bgr_and_rgb_triplets(self):
        for name in COLOR_THEMES:
            bg, fg = get_color_theme(name)
            self.assertEqual(len(bg), 3)
            self.assertEqual(len(fg), 3)

    def test_canvas_presets_have_even_dimensions(self):
        for name in CANVAS_PRESETS:
            w, h = get_canvas_preset(name)
            self.assertEqual(w % 2, 0)
            self.assertEqual(h % 2, 0)

    def test_unknown_preset_raises_key_error(self):
        with self.assertRaises(KeyError):
            get_char_ramp("unknown")
        with self.assertRaises(KeyError):
            get_color_theme("unknown")
        with self.assertRaises(KeyError):
            get_canvas_preset("unknown")


    def test_new_themes_canvases_and_list_presets(self):
        self.assertIn("matrix", COLOR_THEMES)
        self.assertIn("rose", COLOR_THEMES)
        self.assertEqual(get_canvas_preset("portrait_hd"), (720, 1280))
        self.assertEqual(get_canvas_preset("wide_4k"), (3840, 2160))
        summary = list_presets()
        self.assertEqual(set(summary.keys()), {"ramps", "themes", "canvases"})


if __name__ == "__main__":
    unittest.main()
