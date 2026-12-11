"""Background subtraction ("outline") input for the CNN.

The CNN learns whatever is in the box, background included, so a model trained at one wall fails
in another room. Here the laptop first captures the box with no hand in it (the background), and
every frame becomes a 32x32 image that is 255 where the frame differs from that background (the
hand) and 0 elsewhere. The CNN on the FPGA then classifies the hand's shape only.

The step is deliberately simple, per pixel on the same 32x32 grayscale image the board receives:
|frame - background| > THRESH. That keeps it a fixed filter (no learning on the laptop), and small
enough to move into the FPGA later. Two helpers keep it robust:
- lock_exposure() fixes the camera's exposure when the background is captured, if the camera
  can do that without getting darker or slower (many webcams can't). With auto exposure, a hand
  entering the box can make the camera re-brighten everything, so the whole box "changes".
- gain() compensates the remaining global brightness change (and recordings made with auto
  exposure): the background's pixels all share one brightness ratio, the hand's don't.
"""

import cv2
import numpy as np
from PIL import Image

THRESH = 18            # gray levels; webcam frames
PLAIN_THRESH = 24      # original dataset: flat background estimated from the border


def gray32(bgr):
    """Color crop -> the board's 32x32 grayscale (fpga_client.to_gray32)."""
    from fpga_client import to_gray32
    return to_gray32(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))


def gain(gray, bg):
    """Brightness ratio frame/background shared by most pixels (the histogram peak of the
    log ratio). Background pixels agree on it; hand pixels spread out and don't move the peak."""
    lr = np.log((gray.astype(np.float64) + 8) / (bg.astype(np.float64) + 8))
    hist, edges = np.histogram(lr, bins=80, range=(-1.2, 1.2))
    k = int(np.argmax(hist))
    return float(np.exp((edges[k] + edges[k + 1]) / 2))


def outline32(gray, bg, thresh=THRESH, compensate=True):
    """32x32 grayscale frame and background -> 32x32 uint8 outline: 255 = hand, 0 = background."""
    g, b = gray.astype(np.float64), bg.astype(np.float64)
    if compensate:
        b = b * gain(g, b)
    return np.where(np.abs(g - b) > thresh, 255, 0).astype(np.uint8)


def outline_plain32(gray, thresh=PLAIN_THRESH):
    """Outline for the original green-screen images, which are only kept as 32x32 grayscale:
    the background is one flat level, taken as the most common border value."""
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]]).astype(np.int16)
    level = int(np.argmax(np.bincount(border // 4, minlength=64))) * 4 + 2
    return np.where(np.abs(gray.astype(np.int16) - level) > thresh, 255, 0).astype(np.uint8)


def background_from_empty(crops):
    """Background for a recorded session: the per-pixel median of its empty-box crops."""
    return np.median(np.stack(crops), axis=0).astype(np.uint8)


class Background:
    """The captured empty view (a full camera frame), cropped to whatever box is current."""

    def __init__(self):
        self.frame = None
        self.exposure = None

    @property
    def ready(self):
        return self.frame is not None

    def capture(self, cap, frames=8):
        """Average a few frames for less noise. Call with the hand out of the box."""
        stack = []
        for _ in range(frames):
            ok, f = cap.read()
            if ok:
                stack.append(f.astype(np.float32))
        if not stack:
            raise RuntimeError("camera returned no frames")
        self.frame = (sum(stack) / len(stack)).astype(np.uint8)
        return self.frame

    def crop(self, rect):
        x, y, side = rect
        return self.frame[y:y + side, x:x + side]

    def outline(self, crop, rect):
        """Color crop of the current frame -> the CNN's 32x32 outline input."""
        return outline32(gray32(crop), gray32(self.crop(rect)))


def _box_stats(cap, rect, frames):
    """(frames per second, mean box brightness) over a few frames."""
    import time
    x, y, side = rect
    for _ in range(4):
        cap.read()
    t0, means = time.time(), []
    for _ in range(frames):
        ok, f = cap.read()
        if not ok:
            return 0.0, 0.0
        means.append(float(cv2.cvtColor(f[y:y + side, x:x + side], cv2.COLOR_BGR2GRAY).mean()))
    return frames / max(time.time() - t0, 1e-6), float(np.mean(means))


def lock_exposure(cap, rect, frames=8, min_fps=20, min_brightness=0.7):
    """Freeze the camera's exposure, if it can be frozen without making the image worse.

    Measures auto exposure first, then tries manual settings. Many webcams (this laptop's
    included) raise sensor gain only in auto mode, so every manual setting is either much darker
    or much slower (a long exposure drops the frame rate and smears a moving hand). A setting is
    used only if it keeps at least min_fps and min_brightness of the auto brightness; otherwise
    auto exposure stays on and gain() compensates the brightness changes. Returns the exposure
    value locked, or None if auto exposure was kept."""
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)          # DirectShow: 0.75 auto, 0.25 manual
    _, auto_mean = _box_stats(cap, rect, frames)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    best = None
    for value in range(-9, -2):                         # about 1/500 s .. 1/8 s
        if not cap.set(cv2.CAP_PROP_EXPOSURE, value):
            break
        fps, mean = _box_stats(cap, rect, frames)
        if fps < min_fps:
            break                                       # longer exposures are only slower
        if mean >= min_brightness * auto_mean:
            best = value
            break
    if best is None:
        restore_exposure(cap)
        for _ in range(frames * 2):                     # let auto exposure settle again
            cap.read()
        return None
    cap.set(cv2.CAP_PROP_EXPOSURE, best)
    for _ in range(4):
        cap.read()
    return best


def restore_exposure(cap):
    """Give the camera back its automatic exposure and white balance."""
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    cap.set(cv2.CAP_PROP_AUTO_WB, 1)
