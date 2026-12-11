"""Tests for the background-subtraction input (outline.py) and the input-kind plumbing."""

import unittest

import numpy as np

import rps_data
from outline import gain, outline32, outline_plain32


class OutlineTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.bg = rng.integers(40, 200, (32, 32)).astype(np.uint8)
        self.frame = self.bg.copy()
        self.frame[8:24, 10:22] = 250                      # the "hand"

    def test_hand_is_white_background_black(self):
        out = outline32(self.frame, self.bg)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(set(np.unique(out)) <= {0, 255})
        self.assertGreater(out[8:24, 10:22].mean(), 200)
        mask = np.ones_like(out, bool); mask[8:24, 10:22] = False
        self.assertEqual(out[mask].max(), 0)

    def test_empty_box_is_black(self):
        self.assertEqual(outline32(self.bg, self.bg).max(), 0)

    def test_global_brightness_change_is_compensated(self):
        brighter = np.clip(self.bg.astype(float) * 1.3, 0, 255).astype(np.uint8)
        self.assertAlmostEqual(gain(brighter, self.bg), 1.3, delta=0.05)
        self.assertLess(outline32(brighter, self.bg).mean(), 255 * 0.05)
        self.assertGreater(outline32(brighter, self.bg, compensate=False).mean(), 255 * 0.5)

    def test_plain_background_from_border(self):
        g = np.full((32, 32), 120, np.uint8); g[10:20, 10:20] = 30
        out = outline_plain32(g)
        self.assertEqual(out[10:20, 10:20].min(), 255)
        self.assertEqual(int(out.sum()), 255 * 100)


class InputKindTest(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(rps_data.paths("raw")["webcam"], rps_data.WEBCAM)
        self.assertEqual(rps_data.paths("outline")["webcam_dir"].name, "outline")
        with self.assertRaises(ValueError):
            rps_data.paths("color")

    def test_kinds_known(self):
        self.assertIn(rps_data.trained_input(), rps_data.INPUTS)
        self.assertIn(rps_data.board_input(), rps_data.INPUTS)


if __name__ == "__main__":
    unittest.main()
