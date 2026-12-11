"""Play rock-paper-scissors against the FPGA with the laptop webcam.

    python webcam_game.py              against the board (MicroBlaze app running, see docs/microblaze.md)
    python webcam_game.py --offline    no board: the same strategy in Python (rps_game.py) and the
                                       bit-exact INT8 reference model stand in for the FPGA

Press space: "rock... paper... scissors... shoot!". When the countdown starts, the laptop sends
'G' and the FPGA commits to its move from your history, before your hand exists. At "shoot" the
box crop goes to the CNN, which classifies your hand, and the round is scored (the HDMI screen
shows it too). Keys: space play a round, n new game, m mirror view, + / - and i j k l move the
box, q / Esc quit.
"""

import argparse
import time

import cv2
import numpy as np

from fpga_client import CLASSES, OUTCOMES, Board, reference
from rps_game import OfflineOpponent
from webcam_preview import COLORS, PANEL_W, ZOOM, box_rect, is_blank, open_camera, preprocess

COUNTDOWN = ["rock", "paper", "scissors", "shoot!"]
BEAT = 0.55          # seconds per countdown word
CAPTURE_DELAY = 0.2  # after "shoot!", so the hand has landed
OUTCOME_COLORS = {0: (200, 200, 200), 1: (90, 220, 90), 2: (60, 60, 255), 3: (255, 200, 80)}


def text(img, s, org, scale, color, thick=2, center=False):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    if center:
        x -= w // 2
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 4)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def render(frame, rect, mirror, state, banner, last, history, opponent_name, live):
    """Camera view with the box and the countdown / result banner; panel with the score."""
    h, w = frame.shape[:2]
    x, y, side = rect
    view = cv2.flip(frame, 1) if mirror else frame.copy()
    vx = w - x - side if mirror else x
    cv2.rectangle(view, (vx, y), (vx + side, y + side), (255, 255, 255), 3)
    if banner:
        text(view, banner[0], (w // 2, max(y - 20, 100)), 3.0, banner[1], 6, center=True)
    if state == "idle":
        text(view, "space: play   n: new game   q: quit", (w // 2, h - 24), 0.8, (255, 255, 255), 2, center=True)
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
    args = parser.parse_args()

    ref = reference()
    if args.offline:
        opponent, name = OfflineOpponent(ref), "sim"
    else:
        opponent, name = Board(args.port, timeout=5), "FPGA"
        print("board:", " ".join(opponent.ping()))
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
            if state == "idle":
                live = int(np.argmax(ref(preprocess(frame, rect)[1])))
            elif state == "countdown":
                step = int((now - started) / BEAT)
                word = COUNTDOWN[min(step, 3)]
                banner = (word.upper() if step >= 3 else word, (255, 255, 255))
                if now - started >= 3 * BEAT + CAPTURE_DELAY:
                    _, gray = preprocess(frame, rect)
                    r = opponent.finish_round(gray)
                    rounds += 1
                    last = {"gray": gray, "result": r, "score": (r["player_score"], r["fpga_score"])}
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
            cv2.imshow(window, render(frame, rect, mirror, state, banner, last, history, name, live))

            key = cv2.waitKey(1) & 0xFF
            closed = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            if state == "countdown":
                # The board is waiting for the image: finish the round before quitting.
                quit_after |= key in (ord("q"), 27) or closed
                continue
            if key in (ord("q"), 27) or closed:
                break
            elif key == ord(" "):
                opponent.begin_round()
                state, started = "countdown", time.time()
            elif key == ord("n"):
                opponent.new_game()
                last = {"gray": None, "result": None, "score": (0, 0)}
                history, banner, rounds = [], None, 0
                print("new game")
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
        cap.release()
        cv2.destroyAllWindows()
        if state == "countdown":
            # 'G' was sent and the board is waiting for 1024 image bytes; complete the round
            # (a black image is "none": no score, not learned) so 'X' isn't read as pixels.
            opponent.finish_round(np.zeros((32, 32), np.uint8))
        opponent.exit_game()
        s = last["score"]
        print(f"{rounds} rounds, final score you {s[0]} : {s[1]} {name}")


if __name__ == "__main__":
    main()
