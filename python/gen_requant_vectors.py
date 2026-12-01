"""Generate the XSim/Verilator fixture using the Milestone 2A integer reference."""

import argparse
import json
from pathlib import Path
import random

import numpy as np

from int8_reference import requantize


ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "mem" / "milestone_2a"
FIXTURE = ROOT / "tb" / "fixtures" / "requant_vectors.mem"
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def vectors():
    manifest = json.loads((EXPORT / "manifest.json").read_text(encoding="utf-8"))
    layers = manifest["quantization"]["layers"]
    rng = random.Random(0x2B)
    cases = []
    for shift in range(63):
        # Integer neighbors on both sides of rounding and saturation thresholds.
        boundary = (1 << (shift - 1)) if shift else 0
        for center in (boundary, 126 * (1 << shift) + boundary,
                       127 * (1 << shift) + boundary):
            for delta in (-1, 0, 1):
                for sign in (-1, 1):
                    acc = sign * (center + delta)
                    if INT32_MIN <= acc <= INT32_MAX:
                        cases.append((acc, 1, shift))
        for acc in (INT32_MIN, INT32_MAX, -1, 0, 1):
            cases.append((acc, 131071, shift))

    for name in ("conv1", "conv2"):
        multiplier, shift = (layers[name][key] for key in ("multiplier", "shift"))
        raw = [int(line, 16) for line in
               (EXPORT / f"expected_{name}_acc.mem").read_text().splitlines()]
        for word in rng.sample(raw, 256):
            acc = word if word < (1 << 31) else word - (1 << 32)
            cases.append((acc, multiplier, shift))

    for _ in range(512):
        cases.append((rng.randint(INT32_MIN, INT32_MAX), rng.randint(1, 131071),
                      rng.randint(0, 62)))

    for acc, multiplier, shift in dict.fromkeys(cases):
        _, clipped = requantize(np.array([acc], dtype=np.int32), multiplier, shift)
        for relu in (0, 1):
            expected = max(0, int(clipped[0])) if relu else int(clipped[0])
            # Packed MSB first: signed accumulator, multiplier, shift, ReLU, signed result.
            word = (((((acc & 0xFFFFFFFF) << 17) | multiplier) << 6 | shift)
                    << 1 | relu) << 8 | (expected & 0xFF)
            yield f"{word:016X}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare the checked-in fixture")
    args = parser.parse_args()
    lines = list(vectors())
    data = "".join(lines).encode("ascii")
    if args.check:
        if FIXTURE.read_bytes() != data:
            raise SystemExit(f"Stale requantization fixture: {FIXTURE}")
    else:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_bytes(data)
    print(f"{len(lines)} Python reference vectors")


if __name__ == "__main__":
    main()
