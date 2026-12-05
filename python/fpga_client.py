"""Laptop side of the MicroBlaze RPS-CNN system (mb_cnn_top + sw/rps_app).

Sends images and commands over the Urbana board's USB UART (115200 8N1). Needs pyserial
(pip install pyserial); numpy and Pillow as for the rest of python/.

    python fpga_client.py ping
    python fpga_client.py classify photo.jpg [more.png ...]   any image -> 32x32 gray -> FPGA
    python fpga_client.py stored 0 1 2                         the 8 images in the ROM
    python fpga_client.py baseline                             software vs accelerator timing
    python fpga_client.py eval                                 all 216 test images, bit-exact check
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
CLOCK_HZ = 100e6


def load_gray32(path):
    """Same preprocessing as prep_data.py: grayscale, BOX resize to 32x32."""
    im = Image.open(path).convert("L")
    return np.asarray(im.resize((32, 32), Image.BOX), dtype=np.uint8)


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

    def play(self, gray):
        f = [int(v) for v in self.command(b"G" + np.asarray(gray, dtype=np.uint8).tobytes(), "G ")]
        return dict(zip(["player", "fpga", "outcome", "player_score", "fpga_score", "predicted"], f))

    def exit_game(self):
        self.command(b"X", "OK")


def reference():
    """Bit-exact numpy model of the accelerator (export_c_model.infer on the ROM weights)."""
    import export_c_model as m
    model = {
        "w1": m.unpack_weights("conv1_weights", 4, 9),
        "w2": m.unpack_weights("conv2_weights", 8, 36),
        "wf": m.unpack_weights("fc_weights", 4, 288),
        "b1": m.read_mem("conv1_biases"), "b2": m.read_mem("conv2_biases"), "bf": m.read_mem("fc_biases"),
        "mult": m.read_mem("requant_multipliers"), "shift": m.read_mem("requant_shifts"),
    }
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


def cmd_eval(board, args):
    with np.load(DATASET) as data:
        images, labels = data["x_test"], data["y_test"]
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
    with np.load(DATASET) as data:
        images, labels = data["x_test"], data["y_test"]
    print("Rock-paper-scissors vs the FPGA. Each round the FPGA picks its move from your")
    print("history BEFORE it sees your hand, then the CNN classifies your hand.")
    print("Enter r / p / s (a random test photo of that hand), n (no hand), a file path,")
    print("or q to quit.\n")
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
    sub.add_parser("game")
    args = parser.parse_args()

    board = Board(args.port)
    if args.cmd == "ping":
        print("board:", " ".join(board.ping()))
    else:
        {"classify": cmd_classify, "stored": cmd_stored, "baseline": cmd_baseline,
         "eval": cmd_eval, "game": cmd_game}[args.cmd](board, args)


if __name__ == "__main__":
    main()
