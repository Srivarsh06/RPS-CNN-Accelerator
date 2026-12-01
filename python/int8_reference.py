"""Integer-only RPSNet reference. Signed INT32 MACs, widened requantization."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


INT32 = np.iinfo(np.int32)
QMIN, QMAX = -127, 127
MULTIPLIER_MAX = (1 << 17) - 1


@dataclass(frozen=True)
class Layer:
    weights: np.ndarray
    bias: np.ndarray
    multiplier: int = 0
    shift: int = 0


@dataclass(frozen=True)
class Model:
    conv1: Layer
    conv2: Layer
    fc: Layer
    input_peak: int


def quantize_pixels(pixels, input_peak):
    """Convert unsigned grayscale to signed INT8 using the fitted input peak."""
    pixels = np.asarray(pixels)
    if pixels.dtype != np.uint8 or not 1 <= input_peak <= 255:
        raise ValueError("expected uint8 pixels and a nonzero uint8 calibration peak")
    scaled = pixels.astype(np.int32) * QMAX
    rounded = (2 * scaled + input_peak) // (2 * input_peak)
    return np.minimum(rounded, QMAX).astype(np.int8)


def round_shift(value, shift):
    """Signed division by 2**shift, rounding nearest with ties away from zero."""
    wide = np.asarray(value, dtype=np.int64)
    if shift == 0:
        return wide
    rounded = (np.abs(wide) + (1 << (shift - 1))) >> shift
    return np.where(wide < 0, -rounded, rounded)


def requantize(acc, multiplier, shift):
    """Return the unclipped integer and its symmetric INT8 saturation."""
    if not (1 <= multiplier <= MULTIPLIER_MAX and 0 <= shift <= 62):
        raise ValueError("requantization constants exceed their supported range")
    if acc.dtype != np.int32:
        raise ValueError("requantization requires signed INT32 accumulators")
    rounded = round_shift(acc.astype(np.int64) * multiplier, shift)
    return rounded, np.clip(rounded, QMIN, QMAX).astype(np.int8)


def accumulator_bounds(layer):
    """Absolute worst case per output, covering every MAC prefix and bias add."""
    weights = layer.weights.reshape(layer.weights.shape[0], -1).astype(np.int64)
    mac = 128 * np.abs(weights).sum(axis=1, dtype=np.int64)
    biased = mac + np.abs(layer.bias.astype(np.int64))
    return mac, biased


def checked_weights(layer):
    if layer.weights.dtype != np.int8 or layer.bias.dtype != np.int32:
        raise ValueError("expected INT8 weights and INT32 biases")
    _, biased = accumulator_bounds(layer)
    if np.any(biased > INT32.max):
        raise OverflowError("the worst-case accumulator exceeds signed INT32")
    return layer.weights.reshape(layer.weights.shape[0], -1).astype(np.int32)


def conv2d(x, layer):
    """Valid NCHW cross-correlation in (input channel, kernel row, kernel col) order."""
    if x.dtype != np.int8:
        raise ValueError("convolution requires signed INT8 activations")
    weights = checked_weights(layer)
    kh, kw = layer.weights.shape[-2:]
    patches = sliding_window_view(x, (kh, kw), axis=(-2, -1))
    n, _, h, w, _, _ = patches.shape
    taps = patches.transpose(0, 2, 3, 1, 4, 5).reshape(n, h, w, -1)
    mac = taps.astype(np.int32) @ weights.T
    biased = mac + layer.bias
    return mac.transpose(0, 3, 1, 2), biased.transpose(0, 3, 1, 2)


def maxpool2(x):
    """2x2 stride-two max pooling. Drop the final row/column for odd sizes."""
    n, c, h, w = x.shape
    h, w = h // 2, w // 2
    return x[:, :, :2*h, :2*w].reshape(n, c, h, 2, w, 2).max(axis=(3, 5))


def classify(logits):
    """Select the lowest class index on a tie."""
    return np.argmax(logits, axis=-1).astype(np.uint8)


def infer(x, model):
    """Run a batch of (N, 1, 32, 32) INT8 images and return integer stage tensors."""
    if x.ndim != 4 or x.shape[1:] != (1, 32, 32) or x.dtype != np.int8:
        raise ValueError("expected signed INT8 inputs with shape (N, 1, 32, 32)")
    trace = {}
    for name, layer in (("conv1", model.conv1), ("conv2", model.conv2)):
        mac, acc = conv2d(x, layer)
        rounded, quantized = requantize(acc, layer.multiplier, layer.shift)
        relu = np.maximum(quantized, np.int8(0))
        x = maxpool2(relu)
        for suffix, tensor in (("mac", mac), ("acc", acc), ("rounded", rounded),
                               ("q", quantized), ("relu", relu), ("pool", x)):
            trace[f"{name}_{suffix}"] = tensor
    trace["fc_mac"] = x.reshape(len(x), 288).astype(np.int32) @ checked_weights(model.fc).T
    trace["logits"] = trace["fc_mac"] + model.fc.bias
    trace["prediction"] = classify(trace["logits"])
    return trace
