"""Export fixed-width, line-addressed BRAM initialization files and golden traces."""

import argparse
import json
from pathlib import Path

import numpy as np

from int8_reference import QMAX, QMIN, quantize_pixels
from quantize import CLASSES, ROOT, load_net, quantize_all


MEM_DIR = ROOT / "mem/milestone_2a"
NUM_IMAGES = 8   # image ROM depth 8192 = 8 x 32 x 32 (rtl/sync_model_rom.sv)


def write_mem(path, words, bits, signed=False):
    """Write one uppercase, zero-padded hexadecimal word per ascending address."""
    signed_bit = int(signed)
    lo, hi = -(1 << (bits - 1)) if signed else 0, (1 << (bits - signed_bit)) - 1
    mask = (1 << bits) - 1
    with path.open("w", encoding="ascii", newline="\n") as output:
        for word in np.asarray(words).flat:
            value = int(word)
            if not lo <= value <= hi:
                raise ValueError(f"{path.name}: {value} does not fit in {bits} bits")
            output.write(f"{value & mask:0{bits // 4}X}\n")


def pack_weights(weights):
    """Tap-major ROM inside each output group. Lane 0 occupies bits 31:24."""
    if weights.dtype != np.int8 or weights.shape[0] % 4:
        raise ValueError("expected INT8 weights in complete groups of four outputs")
    lanes = weights.reshape(weights.shape[0] // 4, 4, -1).transpose(0, 2, 1)
    octets = lanes.astype(np.int32).astype(np.uint32) & 0xFF
    return np.bitwise_or.reduce(octets << np.array([24, 16, 8, 0], dtype=np.uint32), axis=2)


def select_cases(truth, fp, pred):
    """Pick the first jointly correct sample per class, then diagnostic cases."""
    cases = []

    def add(index, role):
        cases.append({"id": len(cases), "test_index": int(index), "role": role,
                      "label": int(truth[index]), "fp32_prediction": int(fp[index]),
                      "int8_prediction": int(pred[index])})

    for label, name in enumerate(CLASSES):
        candidates = np.flatnonzero((truth == label) & (fp == label) & (pred == label))
        if not candidates.size:
            raise ValueError(f"no jointly correct demo image for {name}")
        add(candidates[0], "demo")

    # Cover every misclassified true class where possible and add prediction changes.
    for label in range(len(CLASSES)):
        errors = np.flatnonzero((truth == label) & (pred != truth))
        if errors.size:
            changed = errors[fp[errors] != pred[errors]]
            add((changed if changed.size else errors)[0], "int8_misclassified")
    for index in np.flatnonzero(fp != pred):
        if index not in {case["test_index"] for case in cases}:
            add(index, "fp32_int8_disagreement")
            break
    # The hardware image ROM holds exactly NUM_IMAGES images: drop the lowest-priority
    # cases, or fill with more correctly classified images, one class at a time.
    del cases[NUM_IMAGES:]
    label = 0
    while len(cases) < NUM_IMAGES:
        used = {case["test_index"] for case in cases}
        candidates = [i for i in np.flatnonzero((truth == label) & (fp == label) & (pred == label))
                      if i not in used]
        if candidates:
            add(candidates[0], "demo_extra")
        label = (label + 1) % len(CLASSES)
    return cases


def export(destination):
    net = load_net()
    model, metadata, report, fp, trace, pixels, truth = quantize_all(net)
    # The MicroBlaze firmware (quantize_upload in sw/rps_app/src/main.c) and
    # fpga_client.reference() hard-code an input peak of 255.
    if model.input_peak != 255:
        raise SystemExit(f"calibration input peak is {model.input_peak}, but the firmware assumes 255")
    cases = select_cases(truth, fp, trace["prediction"])
    indices = [case["test_index"] for case in cases]
    destination.mkdir(parents=True, exist_ok=True)
    files = {}

    def emit(name, words, word_bits, value_bits, signed, shape, axes, address, kind):
        filename = name + ".mem"
        write_mem(destination / filename, words, word_bits, signed and value_bits == word_bits)
        files[filename] = {
            "kind": kind, "word_bits": word_bits, "value_bits": value_bits,
            "value_encoding": "twos_complement" if signed else "unsigned",
            "words": int(words.size), "shape": list(shape), "axes": axes,
            "address": address,
        }

    for name, layer in (("conv1", model.conv1), ("conv2", model.conv2), ("fc", model.fc)):
        packed = pack_weights(layer.weights)
        is_fc = name == "fc"
        tap = "tap = (ic * 6 + row) * 6 + col" if is_fc else "tap = (ic * 3 + ky) * 3 + kx"
        axes = ["output", "feature"] if is_fc else ["output", "ic", "ky", "kx"]
        emit(f"{name}_weights", packed, 32, 8, True, layer.weights.shape, axes,
             f"addr = (output // 4) * {packed.shape[1]} + tap; {tap}; lane = output % 4",
             "parameters")
        emit(f"{name}_biases", layer.bias, 32, 32, True, layer.bias.shape, ["output"],
             "addr = output", "parameters")

    for suffix, bits in (("multiplier", 32), ("shift", 8)):
        params = np.array([getattr(layer, suffix) for layer in (model.conv1, model.conv2)])
        emit(f"requant_{suffix}s", params, bits, bits, False, params.shape, ["conv_stage"],
             "addr = conv_stage (conv1=0, conv2=1)", "parameters")

    def tensor(name, values, bits, signed, kind):
        axes = ["image_id"]
        if values.ndim == 4:
            axes += ["channel", "row", "col"]
            _, c, h, w = values.shape
            address = f"addr = ((image_id * {c} + channel) * {h} + row) * {w} + col"
        elif values.ndim == 2:
            axes.append("class")
            address = "addr = image_id * 4 + class"
        else:
            address = "addr = image_id"
        emit(name, values, bits, bits, signed, values.shape, axes, address, kind)

    gray = pixels[indices, None]
    tensor("images_gray", gray, 8, False, "image")
    tensor("images_int8", quantize_pixels(gray, model.input_peak), 8, True, "image")
    for conv in ("conv1", "conv2"):
        for stage, bits in (("acc", 32), ("q", 8), ("relu", 8), ("pool", 8)):
            name = f"{conv}_{stage}"
            tensor(f"expected_{name}", trace[name][indices], bits, True, "verification")
    tensor("expected_logits", trace["logits"][indices], 32, True, "verification")
    tensor("expected_prediction", trace["prediction"][indices], 8, False, "verification")

    payload = {
        kind: sum(entry["words"] * entry["word_bits"] // 8 for entry in files.values()
                  if entry["kind"] == kind)
        for kind in ("parameters", "image", "verification")
    }
    manifest = {
        "format_version": 1, "class_order": CLASSES, "input": metadata["input"], "quantization": metadata,
        "arithmetic": {"zero_point": 0, "int8_clip": [QMIN, QMAX], "mac_product_bits": 16,
                       "accumulator_bits": 32, "requant_product_bits": 64,
                       "multiplier_signed_bits": 18, "rounding": "nearest_ties_away_from_zero",
                       "conv_sequence": ["mac", "bias", "requantize", "relu", "maxpool"],
                       "fc_sequence": ["mac", "bias", "argmax"],
                       "argmax_tie": "lowest_class_id"},
        "format": {"radix": 16, "words_per_line": 1, "first_address": 0,
                   "text_order": "MSB first", "signed_encoding": "two's complement",
                   "weight_lane_bits_msb_to_lsb": [[31, 24], [23, 16], [15, 8], [7, 0]],
                   "tensor_layout": "NCHW, contiguous last axis, zero-based indices",
                   "logit_scale": metadata["layers"]["fc"]["accumulator_scale"]},
        "images": cases, "files": files, "payload_bytes": payload,
    }
    for name, content in (("manifest.json", manifest), ("metrics.json", report)):
        (destination / name).write_bytes((json.dumps(content, indent=2) + "\n").encode("ascii"))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MEM_DIR)
    args = parser.parse_args()
    manifest = export(args.output)
    print(f"Exported {len(manifest['files'])} ROMs for {len(manifest['images'])} images to {args.output}")
    print("Payload bytes:", manifest["payload_bytes"])


if __name__ == "__main__":
    main()
