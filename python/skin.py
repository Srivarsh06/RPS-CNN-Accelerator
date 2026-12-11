"""Skin-color input for the CNN: a fixed YCrCb threshold, no background capture.

Each pixel of the color box is converted to YCrCb and kept when it falls in a fixed skin range;
the result is a 32x32 image that is 255 on the hand and 0 elsewhere. The CNN on the FPGA then
classifies the hand's silhouette. Compared with background subtraction (outline.py):
- it needs no empty-box background, so moving the camera or the auto exposure re-brightening the
  box (the backlit room) does not wash the whole box white;
- a light hand on a bright wall still separates: skin differs from the wall in color even where
  the two have the same gray level, which is where the gray outline breaks into fragments.

It stays a fixed, non-learned filter, small enough to move into RTL: per pixel a 3x3 integer
color transform (cv2's YCrCb), five comparisons, then a 3x3 open/close and a box resize.

Limits (docs/webcam.md): anything skin-colored in the box counts, so keep faces and bare arms out
of it; a strong color cast (a cool white balance) can push shadowed skin below CR_MIN; and the
range was set on one person's hand, so other skin tones need their own recordings to check.
"""

import cv2
import numpy as np

# Y >= 40 drops near-black pixels whose chroma is noise; Cr/Cb is the usual skin box.
LOWER = (40, 135, 80)     # Y, Cr, Cb
UPPER = (255, 180, 130)
WORK = 64                 # the mask is made at 64x64, then reduced to the CNN's 32x32


def skin_mask(bgr, size=WORK):
    """Color crop (BGR, any size) -> size x size uint8 mask, 1 = skin, after a 3x3 open
    (drops speckle) and close (fills pinholes)."""
    small = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    mask = (cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb), LOWER, UPPER) // 255).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def skin32(bgr):
    """Color crop -> the CNN's 32x32 uint8 input: 255 where at least half of the 2x2 block of
    the 64x64 mask is skin, 0 elsewhere."""
    m = skin_mask(bgr).astype(np.uint16)
    blocks = m.reshape(32, 2, 32, 2).sum(axis=(1, 3))
    return np.where(blocks >= 2, 255, 0).astype(np.uint8)
