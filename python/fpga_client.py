"""Laptop side of the MicroBlaze RPS-CNN system (mb_cnn_top + sw/rps_app).

Sends images and commands over the Urbana board's USB UART (115200 8N1). Needs pyserial
(pip install pyserial); numpy and Pillow as for the rest of python/.

    python fpga_client.py ping
    python fpga_client.py classify photo.jpg [more.png ...]   any image -> 32x32 gray -> FPGA
    python fpga_client.py stored 0 1 2                         the 8 images in the ROM
    python fpga_client.py baseline                             software vs accelerator timing
    python fpga_client.py eval [--webcam]                      all 216 test images (or the webcam
                                                               test sessions), bit-exact check
    python fpga_client.py game                                 play rock-paper-scissors vs the FPGA

Use --port COM5 if the board's port isn't found automatically.
"""

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CLASSES = ["rock", "paper", "scissors", "none"]
OUTCOMES = ["no hand", "you win", "FPGA wins", "tie"]
DATASET = HERE / "data" / "rps32.npz"
WEBCAM_DATASET = HERE / "data" / "webcam32.npz"   # prep_webcam.py
CLOCK_HZ = 100e6


def to_gray32(im):
    """Same preprocessing as prep_data.py: grayscale, BOX resize to 32x32 (PIL image in)."""
    return np.asarray(im.convert("L").resize((32, 32), Image.BOX), dtype=np.uint8)


def load_gray32(path):
    return to_gray32(Image.open(path))


def find_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:   # the Urbana's USB UART is an FTDI-style bridge
        text = f"{p.description} {p.manufacturer} {p.hwid}".lower()
        if "0403" in text or "ftdi" in text or "usb serial" in text:
            return p.device
    if len(ports) == 1:
        return ports[0].device
    names = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
    raise SystemExit(f"can't tell which serial port is the board; use --port. Ports: {names}")


class Board:
    def __init__(self, port, timeout=10.0):
        import serial
        self.ser = serial.Serial(port or find_port(), 115200, timeout=timeout)
        time.sleep(0.1)
        self.ser.reset_input_buffer()

    def line(self):
        raw = self.ser.readline().decode("ascii", errors="replace").strip()
        if not raw:
            raise SystemExit("no reply from the board (is the app running? see docs/microblaze.md)")
        if raw.startswith("E "):
            raise SystemExit(f"board error: {raw[2:]}")
        return raw

    def command(self, payload, prefix):
        self.ser.write(payload)
        while True:   # skip anything stale, e.g. the boot banner
            reply = self.line()
            if reply.startswith(prefix):
                return reply.split()[1:]

    def ping(self):
        return self.command(b"P", "OK")

    def classify(self, gray):
        f = self.command(b"I" + np.asarray(gray, dtype=np.uint8).tobytes(), "R ")
        return int(f[1]), [int(v) for v in f[2:6]], int(f[6])

    def stored(self, image_id):
        f = self.command(b"S" + bytes([image_id]), "R ")
        return int(f[1]), [int(v) for v in f[2:6]], int(f[6])

    def baseline(self, image_id):
        f = [int(v) for v in self.command(b"B" + bytes([image_id]), "B ")]
        keys = ["id", "sw_pred", "hw_pred", "match", "sw_cycles", "hw_cycles", "cnn_cycles"]
        return dict(zip(keys, f))

    def new_game(self):
        self.command(b"N", "OK")

    def set_mode(self, read_hand):
        """'M' 0: the FPGA predicts before the image (fair). 'M' 1: it classifies the hand
        first and plays the move that beats it; the reply takes as long as in mode 0."""
        self.command(b"M" + bytes([int(bool(read_hand))]), "OK")

    def play(self, gray):
        self.begin_round()
        return self.finish_round(gray)

    def begin_round(self, packed=False):
        """Send 'G' alone: the FPGA commits to its move now, before any image exists, then
        waits for the 1024 image bytes (main.c play_round). packed sends 'Q' instead: the image
        must be black/white (the skin mask) and goes as 128 bytes, 11 ms instead of 89 ms."""
        self.packed = packed
        self.ser.write(b"Q" if packed else b"G")
        self.ser.flush()

    def finish_round(self, gray):
        from rps_game import pack_mask
        data = pack_mask(gray) if self.packed else np.asarray(gray, dtype=np.uint8).tobytes()
        f = [int(v) for v in self.command(data, "G ")]
        return dict(zip(["player", "fpga", "outcome", "player_score", "fpga_score", "predicted"], f))

    def exit_game(self):
        self.command(b"X", "OK")


def reference():
    """Bit-exact numpy model of the accelerator (export_c_model.infer on the ROM weights)."""
    import export_c_model as m
    model = m.load_model()
    def run(gray):
        q = np.minimum((2 * gray.astype(np.int64) * 127 + 255) // 510, 127)
        return [int(v) for v in m.infer(q.reshape(1024), model)]
    return run


def cmd_classify(board, args):
    ref = reference()
    for path in args.images:
        gray = load_gray32(path)
        pred, logits, cycles = board.classify(gray)
        exact = "matches" if logits == ref(gray) else "DIFFERS from"
        print(f"{path}: {CLASSES[pred]}  logits {logits}  {cycles} cycles "
              f"({cycles / CLOCK_HZ * 1e6:.1f} us); {exact} the INT8 reference")


def cmd_stored(board, args):
    for i in args.ids or range(8):
        pred, logits, cycles = board.stored(i)
        print(f"image {i}: {CLASSES[pred]}  logits {logits}  {cycles} cycles")


def cmd_baseline(board, args):
    ids = args.ids or range(8)
    sw, hw, cnn, ok = [], [], [], True
    for i in ids:
        r = board.baseline(i)
        sw.append(r["sw_cycles"]); hw.append(r["hw_cycles"]); cnn.append(r["cnn_cycles"])
        ok &= bool(r["match"])
        print(f"image {i}: software {CLASSES[r['sw_pred']]:<8} {r['sw_cycles']:>9} cycles | "
              f"accelerator {CLASSES[r['hw_pred']]:<8} {r['hw_cycles']:>6} cycles "
              f"(core {r['cnn_cycles']}) | logits {'match' if r['match'] else 'MISMATCH'}")
    s, h, c = np.mean(sw), np.mean(hw), np.mean(cnn)
    print(f"\nMicroBlaze software: {s:,.0f} cycles = {s / CLOCK_HZ * 1e3:.2f} ms per image")
    print(f"Accelerator:         {h:,.0f} cycles = {h / CLOCK_HZ * 1e3:.3f} ms per image "
          f"(core {c:,.0f}, AXI/polling overhead {h - c:,.0f})")
    print(f"Speedup: {s / h:.1f}x   software and hardware logits {'identical' if ok else 'DIFFER'}")


def board_dataset(webcam=False):
    """The test data matching the board's model input (raw, outline or skin). Inputs without an
    original dataset (skin) use the webcam test sessions."""
    import rps_data
    kind = rps_data.board_input()
    original = rps_data.original(kind)
    return rps_data.paths(kind)["webcam"] if webcam or original is None else original


def cmd_eval(board, args):
    with np.load(board_dataset(args.webcam)) as data:
        images, labels = data["x_test"], data["y_test"]
    if not len(labels):
        raise SystemExit("the webcam dataset has no test session yet (see prep_webcam.py)")
    if args.limit:
        images, labels = images[:args.limit], labels[:args.limit]
    ref = reference()
    correct = exact = 0
    start = time.time()
    for n, (gray, label) in enumerate(zip(images, labels), 1):
        pred, logits, _ = board.classify(gray)
        correct += pred == label
        exact += logits == ref(gray)
        if n % 24 == 0 or n == len(images):
            print(f"{n}/{len(images)}: accuracy {correct}/{n}, bit-exact {exact}/{n}")
    print(f"\nFPGA accuracy {correct}/{len(images)} = {100 * correct / len(images):.2f}%; "
          f"{exact}/{len(images)} logit sets identical to the INT8 reference "
          f"({time.time() - start:.0f} s, mostly UART transfer)")


def cmd_game(board, args):
    with np.load(board_dataset()) as data:
        images, labels = data["x_test"], data["y_test"]
    if args.read_hand:
        print("Rock-paper-scissors vs the FPGA, read-hand mode: the CNN classifies your hand and")
        print("the FPGA plays the move that beats it.")
    else:
        print("Rock-paper-scissors vs the FPGA. Each round the FPGA picks its move from your")
        print("history BEFORE it sees your hand, then the CNN classifies your hand.")
    print("Enter r / p / s (a random test photo of that hand), n (no hand), a file path,")
    print("or q to quit.\n")
    board.set_mode(args.read_hand)
    board.new_game()
    rounds = 0
    while True:
        choice = input("your move> ").strip()
        if choice in ("q", "quit", ""):
            break
        if choice in ("r", "p", "s", "n"):
            label = "rpsn".index(choice)
            gray = images[random.choice(np.flatnonzero(labels == label))]
            source = f"test photo of {CLASSES[label]}"
        elif Path(choice).exists():
            gray, source = load_gray32(choice), choice
        else:
            print("  r, p, s, n, a file path, or q")
            continue
        r = board.play(gray)
        rounds += 1
        print(f"  {source}: CNN sees {CLASSES[r['player']]}; FPGA expected "
              f"{CLASSES[r['predicted']]} and played {CLASSES[r['fpga']]} -> {OUTCOMES[r['outcome']]}"
              f"   score you {r['player_score']} : {r['fpga_score']} FPGA")
    board.exit_game()
    print(f"{rounds} rounds played")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", help="serial port, e.g. COM5 (default: auto-detect)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    p = sub.add_parser("classify"); p.add_argument("images", nargs="+")
    p = sub.add_parser("stored"); p.add_argument("ids", nargs="*", type=int)
    p = sub.add_parser("baseline"); p.add_argument("ids", nargs="*", type=int)
    p = sub.add_parser("eval"); p.add_argument("--limit", type=int)
    p.add_argument("--webcam", action="store_true", help="the webcam test sessions instead of the original test set")
    p = sub.add_parser("game")
    p.add_argument("--read-hand", action="store_true",
                   help="the FPGA reads your hand before picking its move (wins unless the CNN misreads)")
    args = parser.parse_args()

    board = Board(args.port)
    if args.cmd == "ping":
        print("board:", " ".join(board.ping()))
    else:
        {"classify": cmd_classify, "stored": cmd_stored, "baseline": cmd_baseline,
         "eval": cmd_eval, "game": cmd_game}[args.cmd](board, args)


if __name__ == "__main__":
    main()
