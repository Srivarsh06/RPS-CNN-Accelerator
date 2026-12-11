"""Unit tests and independent scalar replay of the checked-in BRAM images."""

import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from export_mem import MEM_DIR, pack_weights, select_cases, write_mem
from int8_reference import (Layer, Model, accumulator_bounds, classify, conv2d,
                            infer, quantize_pixels, requantize, round_shift)
import rps_data
from quantize import (CLASSES, encode_multiplier, load_net, quantize_all, quantize_bias)


def decode_hex(path, bits, signed=False):
    """Read raw ROM words independently of the exporter and its manifest."""
    lines = path.read_text(encoding="ascii").splitlines()
    pattern = re.compile(f"[0-9A-F]{{{bits // 4}}}")
    if not lines or any(pattern.fullmatch(line) is None for line in lines):
        raise ValueError(f"invalid hex word formatting: {path}")
    values = [int(line, 16) for line in lines]
    if signed:
        values = [signed_word(value, bits) for value in values]
    return np.array(values, dtype=np.int64)


def signed_word(value, bits):
    return value - (1 << bits) if value >= (1 << (bits - 1)) else value


def decode_weights(words, shape):
    output_count = shape[0]
    taps = int(np.prod(shape[1:]))
    result = np.empty((output_count, taps), dtype=np.int8)
    for output in range(output_count):
        group, lane = divmod(output, 4)
        for tap in range(taps):
            word = int(words[group * taps + tap])
            result[output, tap] = signed_word((word >> (24 - 8 * lane)) & 255, 8)
    return result.reshape(shape)


def scalar_trace(image, weights, biases, multipliers, shifts):
    """Literal row/channel/tap loops using Python integers and quotient/remainder rounding."""
    trace = {}
    for index, name in enumerate(("conv1", "conv2")):
        outputs, channels, _, _ = weights[index].shape
        side = image.shape[-1] - 2
        shape = (outputs, side, side)
        acc = np.empty(shape, dtype=np.int32)
        q = np.empty(shape, dtype=np.int8)
        relu = np.empty(shape, dtype=np.int8)
        for output in range(outputs):
            for row in range(side):
                for col in range(side):
                    dot = 0
                    for ic in range(channels):
                        for ky in range(3):
                            for kx in range(3):
                                dot += int(image[ic, row + ky, col + kx]) * int(
                                    weights[index][output, ic, ky, kx])
                    bias_added = dot + int(biases[index][output])
                    acc[output, row, col] = bias_added
                    product = bias_added * int(multipliers[index])
                    denominator = 2 ** int(shifts[index])
                    value, remainder = divmod(abs(product), denominator)
                    if 2 * remainder >= denominator:
                        value += 1
                    if product < 0:
                        value = -value
                    value = min(127, max(-127, value))
                    q[output, row, col] = value
                    relu[output, row, col] = max(0, value)
        image = np.empty((outputs, side // 2, side // 2), dtype=np.int8)
        for output in range(outputs):
            for row in range(side // 2):
                for col in range(side // 2):
                    image[output, row, col] = max(
                        relu[output, 2 * row + dy, 2 * col + dx]
                        for dy in range(2) for dx in range(2))
        trace.update({f"{name}_acc": acc, f"{name}_q": q,
                      f"{name}_relu": relu, f"{name}_pool": image})
    features = [int(image[c, y, x]) for c in range(image.shape[0]) for y in range(6) for x in range(6)]
    logits = [sum(a * int(w) for a, w in zip(features, weights[2][out])) + int(biases[2][out])
              for out in range(4)]
    trace["logits"] = logits
    trace["prediction"] = max(range(4), key=logits.__getitem__)
    return trace


class ArithmeticTests(unittest.TestCase):
    def test_signed_rounding_and_identity(self):
        x = np.arange(-7, 8, dtype=np.int64)
        np.testing.assert_array_equal(round_shift(x, 2),
                                      [-2, -2, -1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 1, 2, 2])
        np.testing.assert_array_equal(round_shift(x, 0), x)
        self.assertEqual(encode_multiplier(0.5), (65536, 17))

    def test_symmetric_saturation_and_wide_product(self):
        extremes = np.array([-2147483648, -128, -127, 0, 127, 128, 2147483647], dtype=np.int32)
        _, clipped = requantize(extremes, 1, 0)
        np.testing.assert_array_equal(clipped, [-127, -127, -127, 0, 127, 127, 127])
        wide, _ = requantize(extremes, 131071, 0)
        self.assertEqual(int(wide[0]), -2147483648 * 131071)
        self.assertEqual(int(wide[-1]), 2147483647 * 131071)

    def test_negative_products_and_bias(self):
        x = np.array([[[[-128, 3]]]], dtype=np.int8)
        layer = Layer(np.array([[[[127, -2]]]], dtype=np.int8), np.array([7], dtype=np.int32))
        mac, acc = conv2d(x, layer)
        self.assertEqual(mac.item(), -16262)
        self.assertEqual(acc.item(), -16255)
        self.assertEqual(acc.dtype, np.int32)
        self.assertEqual(accumulator_bounds(layer)[1].item(), 16519)
        with self.assertRaises(OverflowError):
            conv2d(x, Layer(layer.weights, np.array([2147483647], dtype=np.int32)))

    def test_bias_scaling(self):
        bias = np.array([-0.375, -0.125, 0.0, 0.125, 0.375])
        scaled = quantize_bias(bias, 0.5, 0.5)
        np.testing.assert_array_equal(scaled, [-2, -1, 0, 1, 2])
        self.assertEqual(scaled.dtype, np.int32)
        with self.assertRaises(OverflowError):
            quantize_bias(np.array([2147483648.0]), 1, 1)

    def test_pixels_and_argmax_tie(self):
        pixels = np.array([0, 1, 128, 255], dtype=np.uint8)
        np.testing.assert_array_equal(quantize_pixels(pixels, 255), [0, 0, 64, 127])
        np.testing.assert_array_equal(quantize_pixels(pixels, 254), [0, 1, 64, 127])
        np.testing.assert_array_equal(classify([[-4, -1, -1, -3], [0, 0, 0, 0]]), [1, 0])

    def test_intermediate_tensor_generation(self):
        bias = np.array([0, -4, -3, 0], dtype=np.int32)
        w1 = np.zeros((4, 1, 3, 3), dtype=np.int8)
        w1[0, 0, 1, 2] = 2
        w1[1, 0, 0, 0] = -3
        w2 = np.zeros((8, 4, 3, 3), dtype=np.int8)
        w2[1, 0, 2, 1] = 3
        wf = np.zeros((4, 288), dtype=np.int8)
        wf[3, 36] = 2
        model = Model(Layer(w1, bias, 1, 1), Layer(w2, np.zeros(8, dtype=np.int32), 1, 1),
                      Layer(wf, bias), 255)
        pixels = np.arange(1024, dtype=np.int32).reshape(1, 1, 32, 32) % 100
        trace = infer(pixels.astype(np.int8), model)
        self.assertEqual(list(trace["conv1_acc"][:, 0, 0, :2].flat), [68, 70])
        self.assertEqual(trace["conv1_q"][0, 1, 0, 1], -4)
        self.assertEqual(trace["conv1_relu"][0, 1, 0, 1], 0)
        self.assertEqual(trace["conv1_pool"].shape, (1, 4, 15, 15))
        self.assertEqual(trace["conv2_relu"].shape, (1, 8, 13, 13))
        self.assertEqual(trace["conv2_pool"].shape, (1, 8, 6, 6))
        self.assertEqual(trace["conv2_pool"][0, 1, 0, 0], 127)
        np.testing.assert_array_equal(trace["logits"], [[0, -4, -3, 254]])
        self.assertEqual(trace["prediction"].item(), 3)


class ExportTests(unittest.TestCase):
    def test_memory_serialization(self):
        weights = np.array([[-1, 1], [-128, 2], [127, -3], [0, -4]], dtype=np.int8)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.mem"
            write_mem(path, pack_weights(weights), 32)
            self.assertEqual(path.read_bytes(), b"FF807F00\n0102FDFC\n")
            np.testing.assert_array_equal(decode_weights(decode_hex(path, 32), weights.shape), weights)
            write_mem(path, np.array([-2147483648, -1, 0, 2147483647]), 32, signed=True)
            self.assertEqual(path.read_bytes(), b"80000000\nFFFFFFFF\n00000000\n7FFFFFFF\n")
            with self.assertRaises(ValueError):
                write_mem(path, np.array([256]), 8)
            path.write_bytes(b"00\nG1\n")
            with self.assertRaises(ValueError):
                decode_hex(path, 8)

    def test_independent_decode_and_golden_replay(self):
        manifest = json.loads((MEM_DIR / "manifest.json").read_text(encoding="ascii"))
        metrics = json.loads((MEM_DIR / "metrics.json").read_text(encoding="ascii"))
        cases = manifest["images"]
        self.assertEqual(manifest["format_version"], 1)
        self.assertEqual(manifest["class_order"], CLASSES)
        self.assertEqual(manifest["arithmetic"]["int8_clip"], [-127, 127])
        self.assertEqual(manifest["arithmetic"]["accumulator_bits"], 32)
        self.assertEqual(manifest["arithmetic"]["rounding"], "nearest_ties_away_from_zero")
        self.assertEqual(manifest["format"]["weight_lane_bits_msb_to_lsb"],
                         [[31, 24], [23, 16], [15, 8], [7, 0]])
        self.assertEqual([c["label"] for c in cases if c["role"] == "demo"], list(range(4)))
        self.assertEqual([c["id"] for c in cases], list(range(8)))
        self.assertEqual(len({c["test_index"] for c in cases}), len(cases))
        self.assertTrue(any(c["role"] == "int8_misclassified" for c in cases))
        net = load_net()
        model, metadata, report, fp, reference, pixels, truth = quantize_all(net)
        trained = json.loads((Path(rps_data.HERE) / "model" / "metrics.json").read_text())
        # the main test set: the 216 original images, or the webcam test sessions (skin input)
        has_original = rps_data.paths(rps_data.trained_input())["original"] is not None
        self.assertEqual(report["test_images"], 216 if has_original else trained["n_test"])
        self.assertEqual(report["fp32_correct"], round(trained["test_acc"] * trained["n_test"]))
        self.assertGreaterEqual(report["int8_minus_fp32_percentage_points"], -2)
        self.assertEqual(cases, select_cases(truth, fp, reference["prediction"]))
        self.assertEqual(manifest["quantization"]["input_peak_gray"], model.input_peak)
        self.assertEqual(model.input_peak, 255)   # the firmware's quantize_upload assumes 255
        self.assertEqual(manifest["quantization"]["calibration_images"], len(rps_data.load()[1]))
        self.assertEqual(manifest["format"]["logit_scale"],
                         manifest["quantization"]["layers"]["fc"]["accumulator_scale"])
        for key in ("fp32_correct", "int8_correct", "predictions_agree", "int8_confusion",
                    "test_ranges", "saturation", "accumulators", "requantization_comparison"):
            self.assertEqual(metrics[key], report[key], key)
        checked = set()
        payload = {"parameters": 0, "image": 0, "verification": 0}

        def read(name, word_bits, shape, signed, kind, value_bits=None):
            filename = name + ".mem"
            description = manifest["files"][filename]
            words = decode_hex(MEM_DIR / filename, word_bits, signed and value_bits is None)
            self.assertEqual(description["kind"], kind, filename)
            self.assertEqual(description["word_bits"], word_bits, filename)
            self.assertEqual(description["value_bits"], value_bits or word_bits, filename)
            self.assertEqual(description["value_encoding"], "twos_complement" if signed else "unsigned")
            self.assertEqual(description["shape"], list(shape), filename)
            self.assertEqual(description["words"], words.size, filename)
            self.assertEqual(words.size, np.prod(shape) * (value_bits or word_bits) // word_bits, filename)
            self.assertEqual(len(description["axes"]), len(shape), filename)
            self.assertTrue(description["address"].startswith("addr = "), filename)
            checked.add(filename)
            payload[kind] += words.size * word_bits // 8
            return words if value_bits else words.reshape(shape)

        weights, biases = [], []
        shapes = {name: getattr(model, name).weights.shape for name in ("conv1", "conv2", "fc")}
        self.assertEqual(shapes["conv2"][1], shapes["conv1"][0])
        self.assertEqual(shapes["fc"], (4, shapes["conv2"][0] * 36))
        for name, shape in shapes.items():
            layer = getattr(model, name)
            packed = read(f"{name}_weights", 32, shape, True, "parameters", 8)
            weights.append(decode_weights(packed, shape))
            biases.append(read(f"{name}_biases", 32, (shape[0],), True, "parameters"))
            np.testing.assert_array_equal(weights[-1], layer.weights)
            np.testing.assert_array_equal(biases[-1], layer.bias)
        multipliers = read("requant_multipliers", 32, (2,), False, "parameters")
        shifts = read("requant_shifts", 8, (2,), False, "parameters")
        np.testing.assert_array_equal(multipliers, [model.conv1.multiplier, model.conv2.multiplier])
        np.testing.assert_array_equal(shifts, [model.conv1.shift, model.conv2.shift])

        n = len(cases)
        indices = [c["test_index"] for c in cases]
        gray = read("images_gray", 8, (n, 1, 32, 32), False, "image")
        quantized = read("images_int8", 8, (n, 1, 32, 32), True, "image")
        np.testing.assert_array_equal(gray, pixels[indices, None])
        peak = model.input_peak
        expected_pixels = []
        for pixel in gray.flat:
            quotient, remainder = divmod(int(pixel) * 127, peak)
            expected_pixels.append(min(127, quotient + int(2 * remainder >= peak)))
        np.testing.assert_array_equal(quantized, np.array(expected_pixels).reshape(gray.shape))
        np.testing.assert_array_equal(quantized, quantize_pixels(pixels[indices, None], peak))

        scalar = [scalar_trace(image, weights, biases, multipliers, shifts) for image in quantized]
        stages = {"logits": (32, (4,)), "prediction": (8, ())}
        for name, channels, side in (("conv1", shapes["conv1"][0], 30), ("conv2", shapes["conv2"][0], 13)):
            for stage, bits in (("acc", 32), ("q", 8), ("relu", 8), ("pool", 8)):
                spatial = side // 2 if stage == "pool" else side
                stages[f"{name}_{stage}"] = (bits, (channels, spatial, spatial))
        for stage, (bits, shape) in stages.items():
            decoded = read(f"expected_{stage}", bits, (n, *shape), stage != "prediction", "verification")
            np.testing.assert_array_equal(decoded, reference[stage][indices], err_msg=stage)
            np.testing.assert_array_equal(decoded, [item[stage] for item in scalar], err_msg=stage)
        self.assertEqual(checked, set(manifest["files"]))
        self.assertEqual(checked, {path.name for path in MEM_DIR.glob("*.mem")})
        self.assertEqual(payload, manifest["payload_bytes"])
        print(f"Independently decoded {len(checked)} ROMs and replayed {n} images bit-exactly.")


if __name__ == "__main__":
    unittest.main()
