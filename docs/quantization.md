# Milestone 2A INT8 arithmetic and memory contract

The saved `RPSNet` checkpoint runs on 32×32 grayscale inputs with class IDs 0 rock, 1 paper, 2 scissors, and 3 none. All sizes are channel × height × width. Convolutions are valid cross-correlation with stride 1 and no padding. Pooling is 2×2 max with stride 2 and floor output sizing.

| Stage | Output shape per image | Representation |
| --- | --- | --- |
| Input | 1 × 32 × 32 | Signed INT8, 0 to 127 for grayscale |
| Conv1 bias-added accumulator | 4 × 30 × 30 | Signed INT32 |
| Conv1 requantized / ReLU | 4 × 30 × 30 | Signed INT8 |
| Pool1 | 4 × 15 × 15 | Signed INT8 |
| Conv2 bias-added accumulator | 8 × 13 × 13 | Signed INT32 |
| Conv2 requantized / ReLU | 8 × 13 × 13 | Signed INT8 |
| Pool2 | 8 × 6 × 6 | Signed INT8, trailing row and column discarded |
| FC | 4 | Signed INT32 logits in a shared scale |
| Argmax | Scalar | Class ID 0–3 |

## Calibration and integer arithmetic

Calibration uses the 636 original training images without augmentation. Input scale is the maximum training grayscale pixel divided by `255 * 127` because the FP32 network receives `gray / 255`. Each convolution's output scale is its largest FP32 training activation after ReLU divided by 127. ReLU and pooling share that scale. Each layer has one weight scale, `max(abs(weight)) / 127`. All zero points are zero. Quantize weights by dividing by the corresponding weight scale, rounding to nearest with exact ties away from zero, then clipping to [−127, 127]. Keep the underlying operands signed so the MAC handles negative products and signed inputs; −128 is outside the emitted symmetric range.

For each layer and output, quantize the bias by rounding `bias_fp32 / (input_scale * weight_scale)` to nearest with ties away from zero. Store that signed INT32 value. Bias is added once after the last tap. Each tap multiplies two signed 8-bit operands to produce a signed 16-bit product, sign-extends it to 32 bits, and accumulates in 32 bits. Assert `clr` with the **first tap** of each output group and position. The existing `mac_lane` loads that product on `clr`. Assert `en` with subsequent taps, then sample the result after the last product has reached the MAC. Accumulator bounds below cover all prefixes and the bias add.

Convert grayscale for the inference ROM offline. For `u` in 0–255 and calibration peak `g=255`, the integer equivalent is `min(127, (2 * u * 127 + g) // (2 * g))`. The original uint8 pixels remain available in the HDMI ROM.

For each convolution use the largest shift for which the rounded positive multiplier fits in 17 magnitude bits (18 bits signed). The desired ratio is `input_scale * weight_scale / output_scale`. Both the integer multiplier and the shift are ROM constants.

| Layer | Input scale | Weight scale | Output or logit scale | Multiplier | Shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conv1 | 0.007874015748 | 0.005750008925 | 0.016414084772 | 92555 | 25 |
| Conv2 | 0.016414084772 | 0.014278719744 | 0.037936191859 | 103651 | 24 |
| FC | 0.037936191859 | 0.009090233037 | 0.000344848825 | | |

Use this sequence for each convolution accumulator after bias:

```text
p = signed64(acc) * signed64(multiplier)
if shift == 0:
    rounded = p
else:
    mag = (abs(p) + (1 << (shift - 1))) >> shift
    rounded = -mag if p < 0 else mag
q = clamp(rounded, -127, 127)
relu = max(q, 0)
pooled[c, row, col] = max(relu[c, 2*row+dy, 2*col+dx] for dy, dx in {0,1})
```

Keep the product, magnitude, rounding offset, and signed rounded result in signed 64-bit arithmetic or prove that narrower intermediates give the same result before saturation. Cast explicitly and size the rounding constant in SystemVerilog. This implements nearest rounding with ties away from zero for either sign. For example, dividing −6 by 4 yields −2. Clamp before narrowing to INT8. After the FC bias add, keep the signed INT32 values as logits. Their common unit is `pool2_scale * fc_weight_scale`. Compare logits as signed values and retain the lowest class ID on a tie.

Across the 216 test images, the multiplier approximation differs from rounding with the FP32-derived real scale on 95/777,600 Conv1 values and 32/292,032 Conv2 values, by at most one integer step. After ReLU, 73 and 16 values differ, respectively. The comparison uses the same incoming integer accumulators for each layer.

## ROMs and addressing

`mem/milestone_2a/manifest.json` records every ROM's width, encoding, dimensions, axis order, address formula, image IDs, and quantization constants. Each `.mem` file is uppercase hex, one zero-padded word per line for `$readmemh`, with line 1 at word address 0. Text lists the most-significant digit first. Signed values are two's complement. Grayscale, shift, multiplier storage words, and class predictions are unsigned. Zero-extend a multiplier into a positive 18-bit signed operand before the multiply.

- `conv1_weights.mem`, `conv2_weights.mem`, and `fc_weights.mem` use 32-bit words. Lane `l` occupies `word[31-8*l -: 8]`, in the same order as the existing self-test. Cast each selected byte to signed INT8. For example, weights [−1, −128, 127, 0] serialize as `FF807F00`.
- In convolution weight ROMs, `tap = (ic*3 + ky)*3 + kx`. For output channel `oc`, use `group = oc // 4`, `lane = oc % 4`, and `addr = group * (input_channels * 9) + tap`. Conv1 has 9 words, Conv2 has 72. The broadcast input at output position `(row,col)` is `activation[ic,row+ky,col+kx]`. Handle Conv2 channels 0–3 and 4–7 as two groups with separate dot products.
- In the FC weight ROM, `tap = (channel*6 + row)*6 + col`. Each of the 288 words holds one weight for each class. The shared input tap order matches PyTorch's channel-major flatten.
- Bias ROMs have one signed 32-bit word per output channel or class. The requantization multiplier ROM has two 32-bit words and the shift ROM has two 8-bit words. Both use address 0 for Conv1 and 1 for Conv2.
- Images and intermediate tensor ROMs are image-major, then channel-major, then raster order. At zero-based indices, `addr = ((image_id*C + channel)*H + row)*W + col`. For images it reduces to `image_id*1024 + row*32 + col`. `images_gray.mem` and `images_int8.mem` share this exact ID and pixel mapping. HDMI reads the original unsigned grayscale byte. The accelerator reads the signed INT8 byte.
- Golden tensors include bias-added Conv1/Conv2 accumulators, signed requantized values before ReLU, ReLU outputs, and pooled outputs. Final signed 32-bit logits use `addr = image_id*4 + class`. The 8-bit prediction uses `addr = image_id`. The expected files are simulation fixtures.

The demo bank uses IDs 0–3 for one correctly classified example per class. IDs 4–6 are errors from the rock, paper, and scissors classes. ID 7 is the FP32/INT8 disagreement (test index 152, correctly classified as scissors by INT8). The manifest records original test indices and both predictions.

| Payload | Bytes |
| --- | ---: |
| Weights, biases, multipliers, shifts | 1,550 |
| INT8 image bank, eight images | 8,192 |
| Grayscale image bank, eight images | 8,192 |
| Model and both image banks | 17,934 |
| Golden simulation tensors | 247,336 |
| Total ROM payload on disk before text encoding | 265,270 |

These byte counts exclude BRAM geometry and alignment. A streaming design that writes pooled results needs 900 bytes to hold Pool1 and 288 for Pool2, plus local registers or line buffers as needed. The design can reuse the four MAC lanes for every layer and schedule requantization independently. It issues 20,556 four-lane tap cycles per image before bias, requantization, pooling, and control overhead. Actual latency and BRAM use depend on the later RTL schedule and memory mapping.

## Measured test results

> These are the original model's numbers. The model was retrained on December 4, 2026
> (same architecture): FP32 200/216, INT8 203/216 (93.98%). See [accuracy.md](accuracy.md);
> `mem/milestone_2a/metrics.json` always has the current numbers.

The saved FP32 model scored 190/216 (87.96%). The INT8 reference scored 191/216 (88.43%), a change of +0.46 percentage points. Predictions agreed on 215/216 images (99.54%). The INT8 confusion matrix uses true classes for rows and predicted classes for columns.

| True / predicted | rock | paper | scissors | none |
| --- | ---: | ---: | ---: | ---: |
| rock | 44 | 10 | 0 | 0 |
| paper | 8 | 37 | 3 | 0 |
| scissors | 1 | 3 | 56 | 0 |
| none | 0 | 0 | 0 | 54 |

| Stage | Before clipping | After INT8 clip | After ReLU | After pooling | Values clipped |
| --- | --- | --- | --- | --- | --- |
| Input | [0, 127] | [0, 127] | | | 0/221,184 (0%) |
| Conv1 | [−90, 124] | [−90, 124] | [0, 124] | [0, 124] | 0/777,600 (0%) |
| Conv2 | [−97, 102] | [−97, 102] | [0, 102] | [0, 101] | 0/292,032 (0%) |
| FC | [−169,062, 42,814] | | | | Full signed INT32 logits |

Clipping counts include values strictly outside [−127, 127] before saturation. They exclude ReLU zeros and values already equal to a quantizer endpoint. For each output, `128 * sum(abs(w))` bounds the magnitude of every MAC prefix for any signed INT8 activation. Adding `abs(bias_q)` bounds the bias-added accumulator. The table shows the maximum over outputs for each layer.

| Layer | Worst absolute MAC prefix | Worst absolute with bias | Observed raw MAC | Observed with bias |
| --- | ---: | ---: | --- | --- |
| Conv1 | 67,840 | 72,651 | [−43,950, 49,747] | [−32,572, 44,936] |
| Conv2 | 112,256 | 112,397 | [−15,638, 16,672] | [−15,747, 16,563] |
| FC | 977,408 | 977,834 | [−169,488, 43,346] | [−169,062, 42,814] |

All accumulator bounds fit signed INT32. For these constants the convolution biased inputs fit signed 18 bits. A future implementation can consider using that proven width at the requantizer input to map the multiply to a single DSP48E1. Preserve the INT32 MAC and bias contract and extend the product for rounding. Per-output bounds, exact measured ranges, and both confusion matrices are in `mem/milestone_2a/metrics.json`.

The test suite independently decodes all 20 memory files using fixed-width hex parsing and explicit signed-byte extraction. A scalar Python implementation replays all eight exported INT8 images from the decoded parameters. Each decoded expected tensor is checked against both the scalar replay and the vectorized reference.

## MicroBlaze register interface

Use aligned 32-bit AXI4-Lite words. Register offsets are relative to the accelerator base address. Reserved bits read zero and writes to reserved bits have no effect.

| Offset | Register | Access | Definition |
| --- | --- | --- | --- |
| `0x00` | CONTROL | WO | Bit 0 START, write 1 to request inference |
| `0x04` | STATUS | RO / W1C | Bit 0 BUSY, bit 1 sticky DONE, bit 2 sticky ERROR. Write 1 to bit 1 or 2 to clear that bit |
| `0x08` | IMAGE_ID | RW | Bits 7:0 select an image in the shared manifest ID space (valid IDs 0–7) |
| `0x0C` | PREDICTION | RO | Bits 1:0 class ID |
| `0x10` | LOGIT_ROCK | RO | Signed INT32 |
| `0x14` | LOGIT_PAPER | RO | Signed INT32 |
| `0x18` | LOGIT_SCISSORS | RO | Signed INT32 |
| `0x1C` | LOGIT_NONE | RO | Signed INT32 |
| `0x20` | CYCLE_COUNT | RO | Unsigned accelerator clock cycles, captured at completion |

MicroBlaze writes a valid IMAGE_ID, then writes START once while idle. The accelerator latches the ID, clears DONE, sets BUSY, and autonomously runs input fetch through argmax in custom SystemVerilog. Accept IMAGE_ID writes only while idle. Ignore START writes while busy or with an out-of-range ID. Atomically publish prediction, all logits, and the cycle count on the result commit edge, drop BUSY, and set DONE. Count elapsed accelerator clocks from the accepted start edge to the result commit edge. Completion takes precedence over a simultaneous DONE clear. Hold the published result until the next completion. Software must wait for DONE before reading a new result. Reset clears control, selection, and result registers.

Milestone 2B implements the standalone AXI4-Lite wrapper and adds sticky ERROR for invalid image starts and core failures. The [Milestone 2B integration contract](milestone_2b.md#axi4-lite-integration) defines those cases and the core-side signals. Use those signals directly in standalone inference simulation. The MicroBlaze block design and HDMI display remain future integration work.
