"""The training data shared by train.py, quantize.py, export_mem.py and evaluate.py.

Training uses the original dataset (data/rps32.npz, prep_data.py) plus, when it exists, the
webcam dataset (data/webcam32.npz, prep_webcam.py). The two test sets are kept apart and
scored separately: "original" is the 216-image test set the earlier results use, "webcam"
holds whole recording sessions that training never saw.
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "data" / "rps32.npz"
WEBCAM_DIR = HERE / "data" / "webcam"
WEBCAM = HERE / "data" / "webcam32.npz"


def use_webcam(webcam=None):
    """None means: use the webcam data if prep_webcam.py has built it."""
    if webcam is None:
        return WEBCAM.exists()
    if webcam and not WEBCAM.exists():
        raise SystemExit(f"{WEBCAM.relative_to(HERE)} not found; run prep_webcam.py")
    return webcam


def load(webcam=None):
    """Return (x_train, y_train, tests) with tests = {name: (x_test, y_test)}."""
    with np.load(ORIGINAL) as d:
        x_train, y_train = [d["x_train"]], [d["y_train"]]
        tests = {"original": (d["x_test"], d["y_test"])}
    if use_webcam(webcam):
        with np.load(WEBCAM) as d:
            x_train.append(d["x_train"]); y_train.append(d["y_train"])
            if len(d["y_test"]):
                tests["webcam"] = (d["x_test"], d["y_test"])
    return np.concatenate(x_train), np.concatenate(y_train).astype(np.int64), tests
