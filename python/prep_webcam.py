"""Build data/webcam32.npz from the webcam sessions recorded with webcam_preview.py --collect.

    python prep_webcam.py

Reads data/webcam/<session>/<class>/*.png (32x32 grayscale, exactly the CNN input) and splits
train/test by SESSION, so frames from one recording never land on both sides (frames inside a
burst are near-duplicates, and a per-frame split would inflate test accuracy).

The split is kept in data/webcam/splits.json and is sticky: once a session is assigned it stays
put, so adding sessions never moves old ones between train and test. New sessions are assigned in
recording-time order, and go to test while fewer than a quarter of the sessions are test sessions
(no test session until there are two). Edit splits.json by hand to move a session, for
example to hold out a whole person or room, or set it to "exclude" to leave it out of both
(excluded sessions don't count toward the quarter); rerun this script afterwards.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rps_data import WEBCAM, WEBCAM_DIR   # noqa: E402

CLASSES = ["rock", "paper", "scissors", "none"]
SPLITS = WEBCAM_DIR / "splits.json"
TEST_FRACTION = 0.25


def recorded_at(name):
    """Sort key: the <date>_<time> suffix webcam_preview.py adds, then the name."""
    parts = name.rsplit("_", 2)
    stamp = parts[1] + parts[2] if len(parts) == 3 and (parts[1] + parts[2]).isdigit() else ""
    return stamp, name


def find_sessions(root):
    """Sessions = folders with at least one class folder of PNGs, oldest first."""
    return sorted((p.name for p in root.iterdir()
                   if p.is_dir() and any((p / c).glob("*.png") for c in CLASSES)), key=recorded_at)


def assign_splits(sessions, splits):
    """Sticky split: keep known sessions, add new ones in order. Excluded sessions don't count."""
    splits = {name: side for name, side in splits.items() if name in sessions}
    for name in sessions:
        if name in splits:
            continue
        used = [side for side in splits.values() if side != "exclude"]
        n = len(used) + 1
        target = max(1, round(TEST_FRACTION * n)) if n >= 2 else 0
        test = used.count("test")
        splits[name] = "test" if test < target else "train"
    return splits


def load_session(folder):
    images, labels = [], []
    for label, name in enumerate(CLASSES):
        for png in sorted((folder / name).glob("*.png")):
            im = Image.open(png)
            if im.mode != "L" or im.size != (32, 32):
                raise SystemExit(f"{png}: expected a 32x32 grayscale PNG, got {im.mode} {im.size}")
            images.append(np.asarray(im, dtype=np.uint8))
            labels.append(label)
    return images, labels


def main():
    if not WEBCAM_DIR.is_dir():
        raise SystemExit(f"no {WEBCAM_DIR.relative_to(HERE)}; record with webcam_preview.py --collect NAME first")
    sessions = find_sessions(WEBCAM_DIR)
    if not sessions:
        raise SystemExit("no recorded frames yet")
    old = json.loads(SPLITS.read_text()) if SPLITS.exists() else {}
    splits = assign_splits(sessions, old)
    SPLITS.write_text(json.dumps(dict(sorted(splits.items())), indent=2) + "\n", encoding="ascii")

    data = {side: ([], [], []) for side in ("train", "test")}
    print(f"{'session':<36} {'split':<7}" + "".join(f"{c:>9}" for c in CLASSES))
    for name in sessions:
        images, labels = load_session(WEBCAM_DIR / name)
        if splits[name] not in ("train", "test", "exclude"):
            raise SystemExit(f"splits.json: {name} is '{splits[name]}'; use train, test or exclude")
        if splits[name] != "exclude":
            x, y, s = data[splits[name]]
            x += images; y += labels; s += [name] * len(images)
        counts = np.bincount(labels, minlength=4)
        flag = "  (new)" if name not in old else ""
        print(f"{name:<36} {splits[name]:<7}" + "".join(f"{n:>9}" for n in counts) + flag)
        if splits[name] == "test" and counts.min() == 0:
            print(f"  warning: test session {name} has no {CLASSES[int(np.argmin(counts))]} frames")

    out = {}
    for side, (x, y, s) in data.items():
        out[f"x_{side}"] = np.stack(x) if x else np.zeros((0, 32, 32), np.uint8)
        out[f"y_{side}"] = np.array(y, dtype=np.int64)
        out[f"s_{side}"] = np.array(s, dtype=str)
        print(f"{side}: {len(y)} frames, per class {np.bincount(y, minlength=4).tolist()}")
    if not len(out["y_test"]):
        print("no test session yet: record a second session to get a webcam test score")
    np.savez_compressed(WEBCAM, **out)
    print(f"wrote {WEBCAM.relative_to(HERE)} and {SPLITS.relative_to(HERE)}")


if __name__ == "__main__":
    main()
