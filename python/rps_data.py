"""The training data shared by train.py, quantize.py, export_mem.py, evaluate.py and fpga_client.py.

Three kinds of CNN input exist, and a model is trained on exactly one of them:
  raw      the 32x32 grayscale box (data/rps32.npz, data/webcam/ -> data/webcam32.npz)
  outline  background subtracted, hand = 255 (outline.py; data/rps32_outline.npz,
           data/outline/ -> data/outline32.npz)
  skin     fixed skin-color threshold, hand = 255 (skin.py; data/skin/ -> data/skin32.npz).
           Webcam only: the original photos are kept as grayscale, so they have no skin version.
train.py --input picks one and records it in model/metrics.json; quantize, export and evaluate
follow the trained model, export_mem.py writes it into mem/milestone_2a/manifest.json, and the
webcam tools and fpga_client.py read it from there so the board always gets what it was trained on.

Training uses the original dataset (when the input has one) plus, when it exists, the webcam
dataset of the same input. The test sets are kept apart and scored separately: "original" is the
216-image test set the earlier results use, "webcam" holds whole recording sessions that training
never saw.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
INPUTS = ("raw", "outline", "skin")
MASK_INPUTS = ("outline", "skin")    # binary hand masks: trained with mask augmentation
MODEL_METRICS = HERE / "model" / "metrics.json"
MANIFEST = HERE.parent / "mem" / "milestone_2a" / "manifest.json"

# raw-input paths (kept under their old names)
ORIGINAL = DATA / "rps32.npz"
WEBCAM_DIR = DATA / "webcam"
WEBCAM = DATA / "webcam32.npz"


def paths(kind):
    """{original, webcam_dir, webcam} for one input kind."""
    if kind == "raw":
        return {"original": ORIGINAL, "webcam_dir": WEBCAM_DIR, "webcam": WEBCAM}
    if kind == "outline":
        return {"original": DATA / "rps32_outline.npz", "webcam_dir": DATA / "outline",
                "webcam": DATA / "outline32.npz"}
    if kind == "skin":
        return {"original": None, "webcam_dir": DATA / "skin", "webcam": DATA / "skin32.npz"}
    raise ValueError(f"input must be one of {INPUTS}, got {kind!r}")


def trained_input():
    """Input kind of the model in model/ (models from before the outline work are raw)."""
    if MODEL_METRICS.exists():
        return json.loads(MODEL_METRICS.read_text()).get("input", "raw")
    return "raw"


def board_input():
    """Input kind of the exported model, i.e. what the board's ROMs and the reference expect."""
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text()).get("input", "raw")
    return "raw"


def original(kind):
    """The original dataset for one input kind. The outline version is derived from the raw
    one (outline.outline_plain32) on first use and cached. None if the input has none (skin)."""
    p = paths(kind)["original"]
    if p is None:
        return None
    if kind == "outline" and not p.exists():
        from outline import outline_plain32
        with np.load(ORIGINAL) as d:
            out = {k: (np.stack([outline_plain32(g) for g in d[k]]) if k.startswith("x_") else d[k])
                   for k in d.files}
        np.savez_compressed(p, **out)
    return p


def use_webcam(webcam=None, kind=None):
    """None means: use the webcam data if prep_webcam.py has built it."""
    kind = kind or trained_input()
    w = paths(kind)["webcam"]
    if paths(kind)["original"] is None:
        if webcam is False:
            raise SystemExit(f"the {kind} input has no original dataset: it needs the webcam data")
        webcam = True
    if webcam is None:
        return w.exists()
    if webcam and not w.exists():
        raise SystemExit(f"{w.relative_to(HERE)} not found; run prep_webcam.py")
    return webcam


def load(webcam=None, kind=None):
    """Return (x_train, y_train, tests) with tests = {name: (x_test, y_test)}.
    kind defaults to the input of the trained model."""
    kind = kind or trained_input()
    x_train, y_train, tests = [], [], {}
    if original(kind) is not None:
        with np.load(original(kind)) as d:
            x_train, y_train = [d["x_train"]], [d["y_train"]]
            tests["original"] = (d["x_test"], d["y_test"])
    if use_webcam(webcam, kind):
        with np.load(paths(kind)["webcam"]) as d:
            x_train.append(d["x_train"]); y_train.append(d["y_train"])
            if len(d["y_test"]):
                tests["webcam"] = (d["x_test"], d["y_test"])
    return np.concatenate(x_train), np.concatenate(y_train).astype(np.int64), tests


def main_test(tests):
    """The test set reported first (and exported to the board's image ROM): the original one if
    the input has it, else the held-out webcam sessions."""
    return "original" if "original" in tests else "webcam"
