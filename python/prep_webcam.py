"""Build the webcam dataset from the sessions recorded with webcam_preview.py --collect.

    python prep_webcam.py                    skin input: data/skin/ -> data/skin32.npz
    python prep_webcam.py --input outline    outline input: data/outline/ -> data/outline32.npz
    python prep_webcam.py --input raw        grayscale input: data/webcam/ -> data/webcam32.npz
    python prep_webcam.py --convert          first make skin sessions from the other recordings
    python prep_webcam.py --input outline --convert   first make outline sessions from raw ones

--convert for skin makes data/skin/<session>/ from the saved 128x128 color crops (*_crop.jpg) of
every session in data/webcam/ and data/outline/ that its own splits.json does not exclude
(skin.py; no background is needed). A session in both folders is taken from data/webcam/.

--convert turns each raw session in data/webcam/ that has empty-box (none) frames and is not
excluded into data/outline/<session>/: its background is the median of the empty-box crops, and
every frame's saved color crop becomes an outline (outline.py). Existing outline sessions are
left alone.

Reads <root>/<session>/<class>/*.png (32x32, exactly the CNN input) and splits
train/test by SESSION, so frames from one recording never land on both sides (frames inside a
burst are near-duplicates, and a per-frame split would inflate test accuracy).

The split is kept in <root>/splits.json and is sticky: once a session is assigned it stays
put, so adding sessions never moves old ones between train and test. New sessions are assigned in
recording-time order, and go to test while fewer than a quarter of the sessions are test sessions
(no test session until there are two). Edit splits.json by hand to move a session, for
example to hold out a whole person or room, or set it to "exclude" to leave it out of both
(excluded sessions don't count toward the quarter); rerun this script afterwards.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rps_data   # noqa: E402

CLASSES = ["rock", "paper", "scissors", "none"]
TEST_FRACTION = 0.25
MIN_EMPTY = 20         # empty-box frames needed to estimate a session's background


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


def excluded_in(root):
    f = root / "splits.json"
    return {k for k, v in (json.loads(f.read_text()) if f.exists() else {}).items() if v == "exclude"}


def convert_skin_sessions():
    """data/webcam/<session> and data/outline/<session> crops -> data/skin/<session> masks."""
    import cv2
    from skin import skin32
    out_dir = rps_data.paths("skin")["webcam_dir"]
    done = set()
    for src in (rps_data.WEBCAM_DIR, rps_data.paths("outline")["webcam_dir"]):
        if not src.is_dir():
            continue
        excluded = excluded_in(src)
        for name in find_sessions(src):
            if name in done or (out_dir / name).exists():
                done.add(name)
                continue
            done.add(name)
            if name in excluded:
                print(f"convert: skipping {name} (excluded in {src.name}/splits.json)")
                continue
            n = 0
            for c in CLASSES:
                for png in sorted((src / name / c).glob("*.png")):     # a deleted PNG drops the frame
                    crop = src / name / c / (png.stem + "_crop.jpg")
                    if not crop.exists():
                        continue
                    (out_dir / name / c).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_dir / name / c / png.name), skin32(cv2.imread(str(crop))))
                    n += 1
            print(f"convert: {name}: {n} skin frames" + ("" if n else " (no color crops)"))


def convert_raw_sessions():
    """data/webcam/<session> -> data/outline/<session> for sessions with enough empty frames."""
    import cv2
    from outline import background_from_empty, gray32, outline32
    raw_dir, out_dir = rps_data.WEBCAM_DIR, rps_data.paths("outline")["webcam_dir"]
    excluded = excluded_in(raw_dir)
    for name in find_sessions(raw_dir):
        if (out_dir / name).exists():
            continue
        crops = {c: sorted((raw_dir / name / c).glob("*_crop.jpg")) for c in CLASSES}
        if name in excluded or len(crops["none"]) < MIN_EMPTY:
            why = "excluded" if name in excluded else f"{len(crops['none'])} empty-box frames"
            print(f"convert: skipping {name} ({why})")
            continue
        bg = gray32(background_from_empty([cv2.imread(str(f)) for f in crops["none"]]))
        (out_dir / name).mkdir(parents=True)
        cv2.imwrite(str(out_dir / name / "background32.png"), bg)
        n = 0
        for c, files in crops.items():
            (out_dir / name / c).mkdir()
            for f in files:
                png = out_dir / name / c / f.name.replace("_crop.jpg", ".png")
                cv2.imwrite(str(png), outline32(gray32(cv2.imread(str(f))), bg))
                n += 1
        print(f"convert: {name}: {n} outline frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", choices=rps_data.INPUTS, default="skin")
    parser.add_argument("--convert", action="store_true",
                        help="first make skin (or, with --input outline, outline) sessions from other recordings")
    args = parser.parse_args()
    if args.convert:
        if args.input == "skin":
            convert_skin_sessions()
        elif args.input == "outline":
            convert_raw_sessions()
        else:
            raise SystemExit("--convert makes skin or outline sessions; raw recordings are already raw")
    root, dataset = rps_data.paths(args.input)["webcam_dir"], rps_data.paths(args.input)["webcam"]
    splits_file = root / "splits.json"
    if not root.is_dir():
        raise SystemExit(f"no {root.relative_to(HERE)}; record with webcam_preview.py --collect NAME first")
    sessions = find_sessions(root)
    if not sessions:
        raise SystemExit("no recorded frames yet")
    old = json.loads(splits_file.read_text()) if splits_file.exists() else {}
    splits = assign_splits(sessions, old)
    splits_file.write_text(json.dumps(dict(sorted(splits.items())), indent=2) + "\n", encoding="ascii")

    data = {side: ([], [], []) for side in ("train", "test")}
    print(f"{'session':<36} {'split':<7}" + "".join(f"{c:>9}" for c in CLASSES))
    for name in sessions:
        images, labels = load_session(root / name)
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
    np.savez_compressed(dataset, **out)
    print(f"wrote {dataset.relative_to(HERE)} and {splits_file.relative_to(HERE)}")


if __name__ == "__main__":
    main()
