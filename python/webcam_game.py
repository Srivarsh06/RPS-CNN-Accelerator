"""Play rock-paper-scissors against the FPGA with the laptop webcam.

    python webcam_game.py              against the board (MicroBlaze app running, see docs/microblaze.md)
    python webcam_game.py --offline    no board: the same strategy in Python (rps_game.py) and the
                                       bit-exact INT8 reference model stand in for the FPGA
    python webcam_game.py --read-hand  the FPGA reads your hand, then plays the move that beats it
                                       (h toggles it during play; the console says which mode)

Press space: "rock... paper... scissors... shoot!". When the countdown starts, the laptop sends
'G' and the FPGA commits to its move from your history, before your hand exists. At "shoot" the
box crop goes to the CNN, which classifies your hand, and the round is scored (the HDMI screen
shows it too). In read-hand mode the board classifies the hand first and then picks the move
that beats it; its reply arrives just as fast as in the fair mode, so it looks the same on
screen. Keys: space play a round, n new game, h read-hand mode on/off, m mirror view, + / - and i j k l move the
box, q / Esc quit.

The image sent is what the exported model was trained on (manifest.json "input"): the gray box,
its skin-color mask (skin.py, no setup needed) or its outline. For outline models, take your hand
out of the box and press b before the first round: the camera's exposure is locked and that view
becomes the background; every round's image is then the difference from it (outline.py). Press b
again if you move the camera or the lighting changes.

Every round's 32x32 CNN input (and a 128x128 color crop, plus the background crop for outlines)
is saved under data/<input>/game_<date>_<time>/<class>/ (data/skin/, data/outline/ or
data/webcam/), labeled with what the CNN saw. If it misread you, press
what you actually threw right after the round: r rock, p paper, s scissors, e empty (no hand).
The files move to that class and the round counts as a misread in the summary printed at the end
(and in log.csv). The score and the FPGA's history keep the CNN's reading. Corrected game
sessions are training data for prep_webcam.py like any recorded session. --no-save turns this off.
"""

import argparse
import collections
import csv
import time

import cv2
import numpy as np

import rps_data
from fpga_client import CLASSES, OUTCOMES, Board, reference
from outline import Background, lock_exposure, restore_exposure
from rps_game import OfflineOpponent
from webcam_preview import (COLORS, PANEL_W, WEBCAM_DATA, ZOOM, box_rect, cnn_input, is_blank, open_camera,
                            preprocess)

COUNTDOWN = ["rock", "paper", "scissors", "shoot!"]
BEAT = 0.55          # seconds per countdown word
CAPTURE_DELAY = 0.12  # after "shoot!", so the hand has landed (--capture-delay)
OUTCOME_COLORS = {0: (200, 200, 200), 1: (90, 220, 90), 2: (60, 60, 255), 3: (255, 200, 80)}
CORRECT_KEYS = {ord("r"): 0, ord("p"): 1, ord("s"): 2, ord("e"): 3}


class RoundLog:
    """Saves each round's frame under <root>/game_<date>_<time>/<class>/NNN.png, labeled with the
    CNN's reading, and moves it when the player corrects the label."""

    def __init__(self, root=WEBCAM_DATA, save=True):
        self.root, self.save, self.dir, self.rounds = root, save, None, []

    def add(self, game, gray, crop, result, bg_crop=None):
        entry = {"n": len(self.rounds) + 1, "game": game, "cnn": result["player"], "actual": None,
                 "fpga": result["fpga"], "outcome": result["outcome"], "saved": False}
        if self.save and not is_blank(crop):       # the camera frame, not the (often black) outline
            if self.dir is None:
                self.dir = self.root / f"game_{time.strftime('%Y%m%d_%H%M%S')}"
            self._write(entry, entry["cnn"], gray, crop, bg_crop)
            entry["saved"] = True
        self.rounds.append(entry)
        return entry

    def _paths(self, entry, label):
        folder = self.dir / CLASSES[label]
        stem = f"{entry['n']:03d}"
        return folder / f"{stem}.png", folder / f"{stem}_crop.jpg", folder / f"{stem}_bg.jpg"

    def _write(self, entry, label, gray, crop, bg_crop=None):
        png, jpg, bg = self._paths(entry, label)
        png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(png), gray)
        for path, image in ((jpg, crop), (bg, bg_crop)):
            if image is not None:
                cv2.imwrite(str(path), cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])

    def correct(self, label):
        """Relabel the last round as what the player actually threw."""
        if not self.rounds:
            return None
        entry = self.rounds[-1]
        if entry["saved"]:
            old = self._paths(entry, self.label(entry))
            new = self._paths(entry, label)
            if old[0] != new[0]:
                new[0].parent.mkdir(parents=True, exist_ok=True)
                for a, b in zip(old, new):
                    if a.exists():
                        a.replace(b)
        entry["actual"] = label
        return entry

    @staticmethod
    def label(entry):
        return entry["cnn"] if entry["actual"] is None else entry["actual"]

    def summary(self):
        """Lines for the end of the session, and log.csv next to the frames."""
        if not self.rounds:
            return []
        misreads = collections.Counter((e["cnn"], e["actual"]) for e in self.rounds
                                       if e["actual"] is not None and e["actual"] != e["cnn"])
        wrong = sum(misreads.values())
        lines = [f"CNN misread {wrong} of {len(self.rounds)} rounds "
                 f"({100 * (len(self.rounds) - wrong) / len(self.rounds):.0f}% read correctly; "
                 f"uncorrected rounds count as correct)"]
        lines += [f"  {CLASSES[a]} read as {CLASSES[c]}: {k}" for (c, a), k in misreads.most_common()]
        if self.dir is not None:
            with (self.dir / "log.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["round", "game", "cnn", "actual", "corrected", "fpga", "outcome", "saved"])
                for e in self.rounds:
                    w.writerow([e["n"], e["game"], CLASSES[e["cnn"]], CLASSES[self.label(e)],
                                int(e["actual"] is not None and e["actual"] != e["cnn"]),
                                CLASSES[e["fpga"]], OUTCOMES[e["outcome"]], int(e["saved"])])
            saved = sum(e["saved"] for e in self.rounds)
            lines.append(f"saved {saved} frames to {self.dir}; run prep_webcam.py to add them to the dataset")
        return lines


def text(img, s, org, scale, color, thick=2, center=False):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    if center:
        x -= w // 2
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 4)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def render(frame, rect, mirror, state, banner, last, history, opponent_name, live, need_bg=False):
    """Camera view with the box and the countdown / result banner; panel with the score."""
    h, w = frame.shape[:2]
    x, y, side = rect
    view = cv2.flip(frame, 1) if mirror else frame.copy()
    vx = w - x - side if mirror else x
    cv2.rectangle(view, (vx, y), (vx + side, y + side), (255, 255, 255), 3)
    if banner:
        text(view, banner[0], (w // 2, max(y - 20, 100)), 3.0, banner[1], 6, center=True)
    if need_bg:
        text(view, "take your hand out of the box, then press b", (w // 2, h // 2), 1.0, (80, 200, 255), 2, center=True)
    elif state == "idle":
        text(view, "space: play   n: new game   b: background   q: quit", (w // 2, h - 24), 0.8,
             (255, 255, 255), 2, center=True)
        if last["gray"] is not None:
            text(view, "misread? press what you threw: r p s, e = no hand", (w // 2, h - 56), 0.7,
                 (200, 230, 255), 2, center=True)
        if live is not None:
            text(view, f"laptop preview: {CLASSES[live]}", (vx + 8, y + side - 12), 0.7, COLORS[live], 2)
    if is_blank(frame):
        text(view, "camera image is black: close other programs using the camera", (10, 34), 0.8, (60, 60, 255))

    panel = np.full((h, PANEL_W, 3), 30, np.uint8)
    text(panel, f"you {last['score'][0]} : {last['score'][1]} {opponent_name}", (PANEL_W // 2, 40), 0.8,
         (255, 255, 255), 2, center=True)
    if last["gray"] is not None:
        big = cv2.resize(last["gray"], (32 * ZOOM, 32 * ZOOM), interpolation=cv2.INTER_NEAREST)
        big = cv2.flip(big, 1) if mirror else big
        panel[60:60 + big.shape[0], 22:22 + big.shape[1]] = big[:, :, None]
        r = last["result"]
        yy = 60 + big.shape[0] + 30
        if last.get("actual") is not None and last["actual"] != r["player"]:
            text(panel, f"CNN saw: {CLASSES[r['player']]}, you: {CLASSES[last['actual']]}", (12, yy), 0.6,
                 COLORS[last["actual"]], 2)
        else:
            text(panel, f"CNN saw: {CLASSES[r['player']]}", (12, yy), 0.6, COLORS[r["player"]], 2)
        text(panel, f"{opponent_name} played: {CLASSES[r['fpga']]}", (12, yy + 28), 0.6, COLORS[r["fpga"]], 2)
        text(panel, f"(it expected {CLASSES[r['predicted']]})", (12, yy + 52), 0.5, (200, 200, 200), 1)
        text(panel, OUTCOMES[r["outcome"]], (12, yy + 86), 0.8, OUTCOME_COLORS[r["outcome"]], 2)
        for n, line in enumerate(history[-6:][::-1]):
            text(panel, line, (12, yy + 124 + 22 * n), 0.45, (200, 200, 200), 1)
    return np.hstack([view, panel])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="play without the board")
    parser.add_argument("--port", help="serial port, e.g. COM6 (default: auto-detect)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--box", type=float, default=0.5, help="box side as a fraction of the frame height")
    parser.add_argument("--no-save", action="store_true", help="don't save round frames")
    parser.add_argument("--capture-delay", type=float, default=CAPTURE_DELAY,
                        help=f"seconds after 'shoot!' before the frame is taken (default {CAPTURE_DELAY}); "
                             "raise it if moving hands get misread")
    parser.add_argument("--read-hand", action="store_true",
                        help="the FPGA reads your hand before picking its move (h toggles)")
    args = parser.parse_args()
    kind = rps_data.board_input()
    outline = kind == "outline"
    log, game = RoundLog(rps_data.paths(kind)["webcam_dir"], save=not args.no_save), 1
    bg = Background()
    print(f"CNN input: {kind}" + ("; take your hand out of the box and press b to capture the background"
                                   if outline else ""))

    ref = reference()
    if args.offline:
        opponent, name = OfflineOpponent(ref), "sim"
    else:
        opponent, name = Board(args.port, timeout=5), "FPGA"
        print("board:", " ".join(opponent.ping()))
    read_hand = args.read_hand
    opponent.set_mode(read_hand)
    print(f"mode: {'read hand' if read_hand else 'predict'} (h toggles)")
    opponent.new_game()

    cap, frame = open_camera(args.camera)
    window = f"RPS vs the {'FPGA' if not args.offline else 'simulated FPGA'}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, (frame.shape[1] + PANEL_W) * 4 // 5, frame.shape[0] * 4 // 5)
    frac, center, mirror = args.box, [0.3, 0.5], True
    state, started, quit_after = "idle", 0.0, False
    last = {"gray": None, "result": None, "score": (0, 0)}
    history, banner, rounds = [], None, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera stopped returning frames"); break
            rect = box_rect(frame.shape, frac, center)
            now = time.time()
            live = None
            if state == "idle" and (bg.ready or not outline):
                crop, gray = preprocess(frame, rect)
                live = int(np.argmax(ref(cnn_input(kind, crop, gray, rect, bg))))
            elif state == "countdown":
                step = int((now - started) / BEAT)
                word = COUNTDOWN[min(step, 3)]
                banner = (word.upper() if step >= 3 else word, (255, 255, 255))
                if now - started >= 3 * BEAT + args.capture_delay:
                    crop, gray = preprocess(frame, rect)
                    gray = cnn_input(kind, crop, gray, rect, bg)
                    r = opponent.finish_round(gray)
                    rounds += 1
                    log.add(game, gray, crop, r, bg.crop(rect) if outline else None)
                    last = {"gray": gray, "result": r, "score": (r["player_score"], r["fpga_score"]), "actual": None}
                    exact = ""
                    if not args.offline:
                        exact = "" if int(np.argmax(ref(gray))) == r["player"] else "  (differs from the laptop reference!)"
                    history.append(f"{rounds}: {CLASSES[r['player']]} vs {CLASSES[r['fpga']]}: {OUTCOMES[r['outcome']]}")
                    print(f"round {rounds}: CNN sees {CLASSES[r['player']]}, {name} expected {CLASSES[r['predicted']]} "
                          f"and played {CLASSES[r['fpga']]} -> {OUTCOMES[r['outcome']]}   "
                          f"you {r['player_score']} : {r['fpga_score']} {name}{exact}")
                    banner = (OUTCOMES[r["outcome"]], OUTCOME_COLORS[r["outcome"]])
                    state = "idle"
                    if quit_after:
                        break
            cv2.imshow(window, render(frame, rect, mirror, state, banner, last, history, name, live,
                                      outline and not bg.ready))

            key = cv2.waitKey(1) & 0xFF
            closed = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            if state == "countdown":
                # The board is waiting for the image: finish the round before quitting.
                quit_after |= key in (ord("q"), 27) or closed
                continue
            if key in (ord("q"), 27) or closed:
                break
            elif key == ord("b") and outline:
                print("capturing the background (keep your hand out of the box, ~4 s)...")
                exposure = lock_exposure(cap, rect)
                bg.capture(cap)
                print("background captured" + (f", exposure locked at {exposure}" if exposure is not None
                      else "; auto exposure kept (manual exposure on this camera is too dark or too slow)"))
            elif key == ord(" ") and outline and not bg.ready:
                print("capture the background first: hand out of the box, press b")
            elif key == ord(" "):
                opponent.begin_round(packed=kind == "skin")   # the skin mask is black/white: 128 bytes
                state, started = "countdown", time.time()
            elif key in CORRECT_KEYS and last["result"] is not None:
                actual = CORRECT_KEYS[key]
                log.correct(actual)
                last["actual"] = actual
                cnn = last["result"]["player"]
                print(f"  round {rounds}: you threw {CLASSES[actual]}"
                      + ("" if actual == cnn else f" (CNN misread it as {CLASSES[cnn]})"))
            elif key == ord("n"):
                opponent.new_game()
                last = {"gray": None, "result": None, "score": (0, 0)}
                history, banner, rounds = [], None, 0
                game += 1
                print("new game")
            elif key == ord("h"):
                read_hand = not read_hand
                opponent.set_mode(read_hand)
                print(f"mode: {'read hand' if read_hand else 'predict'}")
            elif key == ord("m"):
                mirror = not mirror
            elif key in (ord("+"), ord("=")):
                frac = min(frac + 0.05, 1.0)
            elif key == ord("-"):
                frac = max(frac - 0.05, 0.2)
            elif key in (ord("j"), ord("l")):
                step = (-0.03 if key == ord("j") else 0.03) * (-1 if mirror else 1)
                center[0] = min(max(center[0] + step, 0.0), 1.0)
            elif key in (ord("i"), ord("k")):
                center[1] = min(max(center[1] + (-0.03 if key == ord("i") else 0.03), 0.0), 1.0)
    finally:
        if outline:
            restore_exposure(cap)
        cap.release()
        cv2.destroyAllWindows()
        if state == "countdown":
            # 'G' was sent and the board is waiting for 1024 image bytes; complete the round
            # (a black image is "none": no score, not learned) so 'X' isn't read as pixels.
            opponent.finish_round(np.zeros((32, 32), np.uint8))
        opponent.exit_game()
        s = last["score"]
        print(f"{rounds} rounds, final score you {s[0]} : {s[1]} {name}")
        for line in log.summary():
            print(line)


if __name__ == "__main__":
    main()
