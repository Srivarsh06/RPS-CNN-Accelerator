"""Live webcam preview of what the RPS CNN sees and predicts (no board needed).

Grabs frames from the laptop webcam, crops the square guide box, applies exactly the
preprocessing the board path uses, and runs the bit-exact INT8 reference model
(fpga_client.reference, the same arithmetic as the accelerator). Use it to see how the current
model copes with webcam frames before playing against the FPGA.

The CNN input is the 32x32 grayscale box (raw), its skin-color mask (skin.py, hand = white, no
setup), or its outline: the difference from a captured empty background, hand = white
(outline.py). --input picks it; by default the preview uses what the exported model was trained
on (mem/milestone_2a/manifest.json) and collect mode records skin sessions. For outlines, first
take your hand out of the box and press b: the camera's exposure is locked and that view becomes
the background. Press b again after moving the camera or if the lighting changes.

    python webcam_preview.py [--camera 0] [--box 0.7] [--input skin|outline|raw]
    python webcam_preview.py --collect rohan        also record labeled training frames

Keys:  q / Esc quit      + / - resize the box     i j k l move the box
       m mirror view     space save a snapshot (webcam_snaps/)
       b                 capture the background (outline input; hand out of the box)
Collect mode adds:
       r p s n           after a short countdown, record a burst of rock / paper /
                         scissors / none frames (move your hand around inside the box;
                         for none, keep the box empty)
       x                 stop the burst early      u delete the last burst

Each --collect run is one session: data/skin/<name>_<date>_<time>/<class>/ (data/outline/ or
data/webcam/ with --input outline or raw). Train/test splits are made by session, so record
several short sessions (different places, lighting, people) rather than one long one. Every frame
is stored as the 32x32 PNG the CNN sees, plus a 128x128 color JPEG of the crop (which
prep_webcam.py --convert can turn into any other input) and, for outlines, the background crop it
was compared with (the JPEGs are not committed to git). Delete any bad frame's PNG to drop it.

Needs opencv-python (pip install opencv-python) plus numpy and Pillow.
"""

import argparse
import collections
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import rps_data
from fpga_client import CLASSES, reference, to_gray32
from outline import Background, lock_exposure, restore_exposure
from skin import skin32

HERE = Path(__file__).resolve().parent
SNAPS = HERE / "webcam_snaps"
WEBCAM_DATA = HERE / "data" / "webcam"
PANEL_W = 300
ZOOM = 8                       # 32x32 shown as 256x256
COLORS = [(80, 160, 255), (90, 220, 90), (255, 160, 60), (170, 170, 170)]   # BGR per class
VOTE_FRAMES = 15


def open_camera(index):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise SystemExit(f"can't open camera {index}; try another --camera index")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # newest frame, not one queued up to ~60 ms ago
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"camera {index} opened but returned no frame")
    return cap, frame


def is_blank(image):
    """A (nearly) all-black image: what Windows cameras deliver when another program
    has the camera, or the lens cover is closed. A real dark room is never this flat."""
    return int(image.max()) <= 12


BLANK_WARNING = ("camera image is black: close other programs using the camera", (60, 60, 255))


def box_rect(shape, frac, center):
    """Square box with side frac * frame height, centered at center (fractions of w, h)."""
    h, w = shape[:2]
    side = int(round(frac * min(h, w)))
    x = int(round(center[0] * w - side / 2))
    y = int(round(center[1] * h - side / 2))
    x = min(max(x, 0), w - side)
    y = min(max(y, 0), h - side)
    return x, y, side


def preprocess(frame, rect):
    """BGR camera frame -> (color crop, 32x32 uint8 gray), as the board will receive it."""
    x, y, side = rect
    crop = frame[y:y + side, x:x + side]
    gray = to_gray32(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    return crop, gray


def cnn_input(kind, crop, gray, rect, bg):
    """The 32x32 image the board gets for this input kind, or None for an outline model whose
    background has not been captured yet. gray is preprocess()'s grayscale box."""
    if kind == "skin":
        return skin32(crop)
    if kind == "outline":
        return bg.outline(crop, rect) if bg.ready else None
    return gray


class Collector:
    """Records labeled bursts of frames into one session folder."""

    def __init__(self, name, frames, interval, delay, root=WEBCAM_DATA):
        # root: data/webcam, data/outline or data/skin, by input kind
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name) or "session"
        self.root = root
        self.dir = root / f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.frames, self.interval, self.delay = frames, interval, delay
        self.bursts = []            # list of (label, [png paths]) in this session
        self.label = None           # class being recorded, or None
        self.start_at = self.last_at = 0.0
        self.agree = 0              # frames in the current burst the model got right
        self.totals = self.count_all()

    def count_all(self):
        """Frames per class over every session on disk (what training will see)."""
        return [len(list(self.root.glob(f"*/{c}/*.png"))) for c in CLASSES]

    def session_counts(self):
        counts = [0] * 4
        for label, paths in self.bursts:
            counts[label] += len(paths)
        return counts

    def start(self, label, now):
        if self.label is None:
            self.label, self.start_at, self.last_at, self.agree = label, now + self.delay, 0.0, 0
            self.bursts.append((label, []))

    def stop(self):
        if self.label is not None:
            self.label = None
            if not self.bursts[-1][1]:
                self.bursts.pop()
            self.totals = self.count_all()

    def undo(self):
        """Cancel the burst being recorded, or else delete the last finished one."""
        if self.label is not None:
            self.label = None
        if self.bursts:
            label, paths = self.bursts.pop()
            for p in paths:
                p.unlink(missing_ok=True)
                p.with_name(p.stem + "_crop.jpg").unlink(missing_ok=True)
                p.with_name(p.stem + "_bg.jpg").unlink(missing_ok=True)
            self.totals = self.count_all()
            return label, len(paths)
        return None

    def update(self, crop, gray, pred, now, bg_crop=None):
        """Save a frame if a burst is recording and the interval has passed. gray is the CNN
        input (grayscale or outline); bg_crop the background it was compared with, if any."""
        if self.label is None or now < self.start_at or now - self.last_at < self.interval:
            return
        if is_blank(crop):          # camera sending nothing: never train on it
            return
        label, paths = self.bursts[-1]
        folder = self.dir / CLASSES[label]
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{len(self.bursts):03d}_{len(paths):03d}"
        png = folder / f"{stem}.png"
        cv2.imwrite(str(png), gray)
        cv2.imwrite(str(folder / f"{stem}_crop.jpg"), cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        if bg_crop is not None:
            cv2.imwrite(str(folder / f"{stem}_bg.jpg"), cv2.resize(bg_crop, (128, 128), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(png)
        self.agree += pred == label
        self.last_at = now
        if len(paths) >= self.frames:
            self.stop()

    def lines(self, now):
        """Status text for the camera view."""
        out = []
        if self.label is not None:
            name = CLASSES[self.label]
            if now < self.start_at:
                out.append((f"{name} in {self.start_at - now:.1f} s", COLORS[self.label]))
            else:
                n = len(self.bursts[-1][1])
                out.append((f"REC {name} {n}/{self.frames}  model agrees {self.agree}/{n}", (60, 60, 255)))
        else:
            out.append(("r p s n: record   u: undo burst", (255, 255, 255)))
        s, t = self.session_counts(), self.totals
        out.append(("session " + " ".join(f"{c[0]}{n}" for c, n in zip(CLASSES, s)) +
                    "   all " + " ".join(f"{c[0]}{n}" for c, n in zip(CLASSES, t)), (255, 255, 255)))
        return out


def render(frame, rect, gray, logits, votes, mirror, fps, lines=(), kind="raw"):
    """Camera view with the guide box, plus a side panel: CNN input, logits, recent votes."""
    h, w = frame.shape[:2]
    x, y, side = rect
    view = cv2.flip(frame, 1) if mirror else frame.copy()
    vx = w - x - side if mirror else x
    pred = int(np.argmax(logits))
    cv2.rectangle(view, (vx, y), (vx + side, y + side), COLORS[pred], 3)
    cv2.putText(view, CLASSES[pred], (vx + 8, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLORS[pred], 3)
    cv2.putText(view, f"{fps:4.1f} fps", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    for n, (text, color) in enumerate(lines):
        org = (10, 34 + 32 * n)
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    panel = np.full((h, PANEL_W, 3), 30, np.uint8)
    big = cv2.resize(gray, (32 * ZOOM, 32 * ZOOM), interpolation=cv2.INTER_NEAREST)
    big = cv2.flip(big, 1) if mirror else big
    top = 22
    panel[top:top + big.shape[0], 22:22 + big.shape[1]] = big[:, :, None]
    cv2.putText(panel, f"CNN input (32x32{'' if kind == 'raw' else ', ' + kind})", (22, top - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    yb = top + big.shape[0] + 30
    scale = max(1, max(abs(int(v)) for v in logits))
    for c, name in enumerate(CLASSES):
        yy = yb + 30 * c
        length = int(120 * max(int(logits[c]), 0) / scale)
        cv2.rectangle(panel, (96, yy - 14), (96 + length, yy + 2), COLORS[c], -1)
        weight = 2 if c == pred else 1
        cv2.putText(panel, f"{name:<8}", (12, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), weight)
        cv2.putText(panel, str(int(logits[c])), (224, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    yv = yb + 4 * 30 + 16
    cv2.putText(panel, f"last {len(votes)} frames:", (12, yv), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    counts = np.bincount(np.asarray(votes, dtype=int), minlength=4)
    for c, name in enumerate(CLASSES):
        cv2.putText(panel, f"{name} {100 * counts[c] / max(len(votes), 1):3.0f}%", (12 + 140 * (c % 2), yv + 24 + 22 * (c // 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[c], 1)
    return np.hstack([view, panel])


def save_snapshot(crop, gray, pred):
    SNAPS.mkdir(exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}_{CLASSES[pred]}"
    cv2.imwrite(str(SNAPS / f"{stem}_crop.png"), crop)
    cv2.imwrite(str(SNAPS / f"{stem}_32.png"), gray)
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--box", type=float, default=0.5, help="box side as a fraction of the frame height "
                        "(default 0.5: the hand should fill most of the box, as in the training photos)")
    parser.add_argument("--collect", metavar="NAME", help="record labeled frames into data/skin/NAME_<date>_<time>/ "
                        "(data/outline/ or data/webcam/ with --input outline or raw)")
    parser.add_argument("--input", choices=rps_data.INPUTS, help="CNN input: skin, outline or raw grayscale "
                        "(default: what the exported model uses; skin when collecting)")
    parser.add_argument("--frames", type=int, default=40, help="frames per burst (default 40)")
    parser.add_argument("--interval", type=float, default=0.15, help="seconds between saved frames (default 0.15)")
    parser.add_argument("--delay", type=float, default=2.0, help="countdown before a burst starts (default 2 s)")
    args = parser.parse_args()

    ref = reference()
    model_input = rps_data.board_input()
    kind = args.input or ("skin" if args.collect else model_input)
    outline = kind == "outline"
    root = rps_data.paths(kind)["webcam_dir"]
    collector = Collector(args.collect, args.frames, args.interval, args.delay, root) if args.collect else None
    cap, frame = open_camera(args.camera)
    bg = Background()
    print(f"CNN input: {kind}" + ("" if kind == model_input else
          f" (the exported model expects {model_input}: its predictions here are not meaningful)"))
    if outline:
        print("take your hand out of the box and press b to capture the background")
    print(f"camera {args.camera}: {frame.shape[1]}x{frame.shape[0]}. Keys: q quit, +/- box, ijkl move, m mirror, space snapshot")
    if collector:
        print(f"collecting into {collector.dir.relative_to(HERE)}: r p s n record a burst, x stop, u undo")
    # Default box to the side of the face (screen right in the mirrored view), so the hand,
    # not the face and body, is what fills the 32x32 image.
    frac, center, mirror = args.box, [0.3, 0.5], True
    votes = collections.deque(maxlen=VOTE_FRAMES)
    window = "RPS CNN webcam preview (INT8 reference)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, (frame.shape[1] + PANEL_W) * 4 // 5, frame.shape[0] * 4 // 5)
    if is_blank(frame):
        print("warning: the camera image is black. Close other programs using the camera "
              "(another webcam_preview window, Zoom, Teams, Camera) or open the lens cover.")
    last = time.time(); fps = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera stopped returning frames"); break
            rect = box_rect(frame.shape, frac, center)
            crop, gray = preprocess(frame, rect)
            gray = cnn_input(kind, crop, gray, rect, bg)
            if gray is None:                       # outline input before b
                gray = np.zeros((32, 32), np.uint8)
            logits = ref(gray)
            pred = int(np.argmax(logits))
            votes.append(pred)
            now = time.time(); fps = 0.9 * fps + 0.1 / max(now - last, 1e-6); last = now
            lines = []
            if collector:
                if not outline or bg.ready:
                    collector.update(crop, gray, pred, now, bg.crop(rect) if outline else None)
                lines = collector.lines(now)
            if outline and not bg.ready:
                lines = [("hand out of the box, then press b (background)", (80, 200, 255))] + list(lines)
            if is_blank(frame):
                lines = [BLANK_WARNING] + list(lines)
            cv2.imshow(window, render(frame, rect, gray, logits, votes, mirror, fps, lines, kind))

            key = cv2.waitKey(1) & 0xFF
            if outline and key == ord("b"):
                if collector and collector.label is not None:
                    collector.stop()
                print("capturing the background (keep your hand out of the box, ~4 s)...")
                exposure = lock_exposure(cap, rect)
                bg.capture(cap)
                print("background captured" + (f", exposure locked at {exposure}" if exposure is not None
                      else "; auto exposure kept (manual exposure on this camera is too dark or too slow)"))
                continue
            if collector and outline and not bg.ready and key in (ord("r"), ord("p"), ord("s"), ord("n")):
                print("capture the background first: hand out of the box, press b")
                continue
            if collector and key in (ord("r"), ord("p"), ord("s"), ord("n")):
                collector.start("rpsn".index(chr(key)), now)
                continue
            if collector and key == ord("x"):
                collector.stop()
                continue
            if collector and key == ord("u"):
                undone = collector.undo()
                if undone:
                    print(f"deleted the last burst ({undone[1]} {CLASSES[undone[0]]} frames)")
                continue
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key in (ord("+"), ord("=")):
                frac = min(frac + 0.05, 1.0)
            elif key == ord("-"):
                frac = max(frac - 0.05, 0.2)
            elif key in (ord("j"), ord("l")):   # left/right on screen, so flip when mirrored
                step = (-0.03 if key == ord("j") else 0.03) * (-1 if mirror else 1)
                center[0] = min(max(center[0] + step, 0.0), 1.0)
            elif key in (ord("i"), ord("k")):
                center[1] = min(max(center[1] + (-0.03 if key == ord("i") else 0.03), 0.0), 1.0)
            elif key == ord("m"):
                mirror = not mirror
            elif key == ord(" "):
                print("saved", save_snapshot(crop, gray, pred), "logits", [int(v) for v in logits])
    finally:
        if outline:
            restore_exposure(cap)
        cap.release()
        cv2.destroyAllWindows()
        if collector:
            collector.stop()
            s = collector.session_counts()
            print(f"session {collector.dir.name}: " + ", ".join(f"{n} {c}" for c, n in zip(CLASSES, s)))
            print("all sessions: " + ", ".join(f"{n} {c}" for c, n in zip(CLASSES, collector.totals)))


if __name__ == "__main__":
    main()
