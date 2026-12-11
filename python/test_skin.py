"""Tests for the skin-color input (skin.py), its training augmentation and data plumbing."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

import prep_webcam
import rps_data
from skin import skin32, skin_mask
from train import augment_mask

SKIN_BGR = (120, 150, 210)    # a typical lit hand: Y ~163, Cr ~165, Cb ~102
WALL_BGR = (170, 180, 175)    # gray-green wall, same brightness range


def box(bgr, size=128):
    return np.full((size, size, 3), bgr, np.uint8)


class SkinTest(unittest.TestCase):
    def test_reference_colors(self):
        ycc = cv2.cvtColor(np.array([[SKIN_BGR, WALL_BGR]], np.uint8), cv2.COLOR_BGR2YCrCb)[0]
        self.assertTrue(135 <= ycc[0, 1] <= 180 and 80 <= ycc[0, 2] <= 130)
        self.assertFalse(135 <= ycc[1, 1] <= 180)

    def test_hand_is_white_wall_is_black(self):
        img = box(WALL_BGR)
        img[32:96, 40:88] = SKIN_BGR
        out = skin32(img)
        self.assertEqual(out.shape, (32, 32))
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(set(np.unique(out)) <= {0, 255})
        self.assertEqual(out[9:23, 11:21].min(), 255)        # inside the hand
        self.assertEqual(out[:6].max(), 0)                    # wall above it
        self.assertEqual(out.max(), 255)                      # calibration needs a 255 peak

    def test_empty_dark_and_bright_boxes_are_black(self):
        for bgr in (WALL_BGR, (0, 0, 0), (20, 25, 30), (255, 255, 255)):
            self.assertEqual(skin32(box(bgr)).max(), 0, bgr)

    def test_no_background_needed_brightness_change(self):
        """Exposure scaling the whole box (the outline's failure) keeps the skin mask."""
        img = box(WALL_BGR); img[32:96, 40:88] = SKIN_BGR
        brighter = np.clip(img.astype(float) * 1.25, 0, 255).astype(np.uint8)
        self.assertGreater((skin32(img) == skin32(brighter)).mean(), 0.97)

    def test_speckle_removed(self):
        img = box(WALL_BGR)
        img[::16, ::16] = SKIN_BGR          # isolated skin-colored pixels
        self.assertEqual(skin_mask(img).max(), 0)

    def test_any_crop_size(self):
        img = box(WALL_BGR, 300); img[100:200, 100:200] = SKIN_BGR
        self.assertEqual(skin32(img).shape, (32, 32))


class AugmentMaskTest(unittest.TestCase):
    def test_shape_and_range(self):
        torch.manual_seed(0); np.random.seed(0)
        x = torch.zeros(64, 1, 32, 32); x[:, :, 8:24, 10:22] = 1
        y = augment_mask(x.clone())
        self.assertEqual(y.shape, x.shape)
        self.assertGreaterEqual(float(y.min()), 0.0)
        self.assertLessEqual(float(y.max()), 1.0)
        self.assertFalse(torch.equal(x, y))

    def test_empty_mask_stays_mostly_empty(self):
        torch.manual_seed(1); np.random.seed(1)
        y = augment_mask(torch.zeros(256, 1, 32, 32))
        self.assertLess(float(y.mean()), 0.05)        # only speckle and the rare white-out band


class SkinDataTest(unittest.TestCase):
    def test_paths_and_no_original(self):
        p = rps_data.paths("skin")
        self.assertIsNone(p["original"])
        self.assertEqual(p["webcam_dir"].name, "skin")
        self.assertIsNone(rps_data.original("skin"))
        self.assertIn("skin", rps_data.MASK_INPUTS)

    def test_main_test(self):
        self.assertEqual(rps_data.main_test({"original": 0, "webcam": 0}), "original")
        self.assertEqual(rps_data.main_test({"webcam": 0}), "webcam")

    def test_skin_requires_webcam(self):
        with self.assertRaises(SystemExit):
            rps_data.use_webcam(False, "skin")

    def test_convert_from_crops(self):
        """prep_webcam --convert: color crops of raw/outline sessions -> skin PNGs; excluded
        sessions and frames whose PNG was deleted are skipped."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw, outl, skin = tmp / "webcam", tmp / "outline", tmp / "skin"
            hand = box(WALL_BGR); hand[32:96, 40:88] = SKIN_BGR
            for root, name in ((raw, "a_20260101_000001"), (raw, "b_20260101_000002"), (outl, "c_20260101_000003")):
                for c in ("rock", "none"):
                    d = root / name / c; d.mkdir(parents=True)
                    for i in range(2):
                        cv2.imwrite(str(d / f"001_{i:03d}.png"), np.zeros((32, 32), np.uint8))
                        cv2.imwrite(str(d / f"001_{i:03d}_crop.jpg"), hand if c == "rock" else box(WALL_BGR))
            (raw / "splits.json").write_text('{"b_20260101_000002": "exclude"}')
            (raw / "a_20260101_000001" / "rock" / "001_001.png").unlink()
            fake = {"raw": {"webcam_dir": raw}, "outline": {"webcam_dir": outl}, "skin": {"webcam_dir": skin}}
            with mock.patch.object(rps_data, "WEBCAM_DIR", raw), \
                 mock.patch.object(rps_data, "paths", lambda k: fake[k]), \
                 mock.patch("builtins.print"):
                prep_webcam.convert_skin_sessions()
            self.assertEqual(sorted(p.name for p in skin.iterdir()), ["a_20260101_000001", "c_20260101_000003"])
            self.assertEqual(len(list((skin / "a_20260101_000001" / "rock").glob("*.png"))), 1)
            rock = cv2.imread(str(skin / "c_20260101_000003" / "rock" / "001_000.png"), cv2.IMREAD_GRAYSCALE)
            none = cv2.imread(str(skin / "c_20260101_000003" / "none" / "001_000.png"), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(rock.max(), 255)
            self.assertEqual(none.max(), 0)


if __name__ == "__main__":
    unittest.main()
