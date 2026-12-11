"""Training-only static calibration and evaluation of the saved RPSNet."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import rps_data
from int8_reference import (INT32, MULTIPLIER_MAX, QMAX, QMIN, Layer, Model,
                            accumulator_bounds, infer, quantize_pixels)
from train import CLASSES, RPSNet


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "python/model/rps_cnn.pt"


def round_away(value):
    value = np.asarray(value, dtype=np.float64)
    return np.copysign(np.floor(np.abs(value) + 0.5), value)


def quantize_bias(bias, input_scale, weight_scale):
    rounded = round_away(bias / (input_scale * weight_scale))
    if not np.all(np.isfinite(rounded) & (rounded >= INT32.min) & (rounded <= INT32.max)):
        raise OverflowError("bias outside signed INT32 range")
    return rounded.astype(np.int32)


def encode_multiplier(ratio):
    """Closest positive signed-18-bit multiplier at the largest legal shift."""
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("requantization ratio must be finite and positive")
    for shift in range(62, -1, -1):
        multiplier = int(round_away(ratio * (1 << shift)))
        if 1 <= multiplier <= MULTIPLIER_MAX:
            return multiplier, shift
    raise ValueError(f"unrepresentable requantization ratio: {ratio}")


def quantize_layer(module, input_scale, output_scale=None):
    weights = module.weight.detach().numpy().astype(np.float64)
    weight_scale = float(np.max(np.abs(weights))) / QMAX or 1.0
    weights = np.clip(round_away(weights / weight_scale), QMIN, QMAX).astype(np.int8)
    bias = quantize_bias(module.bias.detach().numpy().astype(np.float64), input_scale, weight_scale)
    acc_scale = input_scale * weight_scale
    metadata = {"input_scale": input_scale, "weight_scale": weight_scale,
                "accumulator_scale": acc_scale}
    if output_scale is None:
        return Layer(weights, bias), metadata
    ratio = acc_scale / output_scale
    multiplier, shift = encode_multiplier(ratio)
    metadata.update(output_scale=output_scale, ideal_ratio=ratio,
                    implemented_ratio=multiplier / (1 << shift),
                    multiplier=multiplier, shift=shift)
    return Layer(weights, bias, multiplier, shift), metadata


def load_net():
    torch.set_num_threads(1)
    return RPSNet.load(CHECKPOINT).eval()


def float_input(images):
    return torch.from_numpy(images).to(torch.float32).unsqueeze(1) / 255


@torch.inference_mode()
def calibrate(net, train_images):
    """Fit symmetric scales from training pixels and FP32 post-ReLU maxima only."""
    input_peak = max(1, int(train_images.max()))
    peaks = [0.0, 0.0]
    for start in range(0, len(train_images), 32):
        x = float_input(train_images[start:start + 32])
        for index, conv in enumerate((net.conv1, net.conv2)):
            relu = F.relu(conv(x))
            peaks[index] = max(peaks[index], relu.max().item())
            x = F.max_pool2d(relu, 2)
    input_scale = input_peak / (255 * QMAX)
    scale1, scale2 = (peak / QMAX or 1.0 for peak in peaks)
    conv1, info1 = quantize_layer(net.conv1, input_scale, scale1)
    conv2, info2 = quantize_layer(net.conv2, scale1, scale2)
    fc, info_fc = quantize_layer(net.fc, scale2)
    metadata = {"calibration_split": "train", "calibration_images": len(train_images),
                "input_peak_gray": input_peak, "train_relu_peaks_fp32": peaks,
                "layers": {"conv1": info1, "conv2": info2, "fc": info_fc}}
    return Model(conv1, conv2, fc, input_peak), metadata


@torch.inference_mode()
def float_predictions(net, pixels):
    return net(float_input(pixels)).argmax(dim=1).numpy()


def range_of(tensor):
    return [int(tensor.min()), int(tensor.max())]


def clipping(before):
    low = int(np.count_nonzero(before < QMIN))
    high = int(np.count_nonzero(before > QMAX))
    return {"low": low, "high": high, "count": before.size, "rate": (low + high) / before.size}


def confusion(truth, pred):
    return np.bincount(truth.astype(np.int64) * len(CLASSES) + pred,
                       minlength=len(CLASSES)**2).reshape(len(CLASSES), -1).tolist()


def evaluate(net, pixels, truth, model, metadata):
    inputs = quantize_pixels(pixels, model.input_peak)[:, None]
    trace = infer(inputs, model)
    fp = float_predictions(net, pixels)
    pred = trace["prediction"]
    fp_correct = int(np.count_nonzero(fp == truth))
    int_correct = int(np.count_nonzero(pred == truth))
    agree = int(np.count_nonzero(fp == pred))
    report = {"classes": CLASSES, "test_images": len(truth), "fp32_correct": fp_correct,
              "int8_correct": int_correct, "predictions_agree": agree,
              "fp32_accuracy": fp_correct / len(truth), "int8_accuracy": int_correct / len(truth),
              "int8_minus_fp32_percentage_points": 100 * (int_correct - fp_correct) / len(truth),
              "prediction_agreement": agree / len(truth), "fp32_confusion": confusion(truth, fp),
              "int8_confusion": confusion(truth, pred), "quantization": metadata,
              "test_ranges": {"input": range_of(inputs), "logits": range_of(trace["logits"])},
              "saturation": {"input": clipping((2 * pixels.astype(np.int32) * QMAX +
                                                model.input_peak) // (2 * model.input_peak))},
              "accumulators": {}, "requantization_comparison": {}}
    for name, layer in (("conv1", model.conv1), ("conv2", model.conv2), ("fc", model.fc)):
        mac, biased = accumulator_bounds(layer)
        acc_name = "logits" if name == "fc" else f"{name}_acc"
        report["accumulators"][name] = {
            "worst_abs_mac_prefix_by_output": mac.tolist(),
            "worst_abs_after_bias_by_output": biased.tolist(),
            "observed_mac": range_of(trace[f"{name}_mac"]),
            "observed_after_bias": range_of(trace[acc_name]),
        }
        if name == "fc":
            continue
        for stage in ("rounded", "q", "relu", "pool"):
            report["test_ranges"][f"{name}_{stage}"] = range_of(trace[f"{name}_{stage}"])
        rounded = trace[f"{name}_rounded"]
        report["saturation"][name] = clipping(rounded)
        ideal = round_away(trace[acc_name] * metadata["layers"][name]["ideal_ratio"])
        ideal_q = np.clip(ideal, QMIN, QMAX).astype(np.int8)
        report["requantization_comparison"][name] = {
            "elements": ideal.size,
            "rounded_differences": int(np.count_nonzero(ideal != rounded)),
            "maximum_absolute_rounded_delta": int(np.max(np.abs(ideal - rounded))),
            "int8_differences": int(np.count_nonzero(ideal_q != trace[f"{name}_q"])),
            "post_relu_differences": int(np.count_nonzero(np.maximum(ideal_q, 0) != trace[f"{name}_relu"])),
        }
    return report, fp, trace


def score(net, pixels, truth, model):
    """FP32 and INT8 accuracy and confusion on one test set."""
    fp = float_predictions(net, pixels)
    pred = infer(quantize_pixels(pixels, model.input_peak)[:, None], model)["prediction"]
    return {"test_images": len(truth),
            "fp32_correct": int(np.count_nonzero(fp == truth)),
            "int8_correct": int(np.count_nonzero(pred == truth)),
            "fp32_accuracy": float(np.mean(fp == truth)), "int8_accuracy": float(np.mean(pred == truth)),
            "predictions_agree": int(np.count_nonzero(fp == pred)),
            "int8_confusion": confusion(truth, pred)}


def quantize_all(net):
    """Calibrate on every training image (original + webcam) and evaluate each test set.
    The detailed report is on the main test set (rps_data.main_test: the original one, or the
    webcam test sessions for inputs without it); others get a score() summary."""
    kind = rps_data.trained_input()
    x_train, _, tests = rps_data.load()
    model, metadata = calibrate(net, x_train)
    metadata["calibration_sources"] = ((["original"] if rps_data.paths(kind)["original"] else []) +
                                       (["webcam"] if rps_data.use_webcam() else []))
    metadata["input"] = kind
    main = rps_data.main_test(tests)
    if main not in tests:
        raise SystemExit("no test set: the webcam dataset needs a test session (prep_webcam.py)")
    metadata["main_test"] = main
    pixels, truth = tests[main]
    report, fp, trace = evaluate(net, pixels, truth, model, metadata)
    report["other_test_sets"] = {name: score(net, x, y, model) for name, (x, y) in tests.items()
                                 if name != main}
    return model, metadata, report, fp, trace, pixels, truth


def main():
    net = load_net()
    _, _, report, _, _, _, _ = quantize_all(net)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
