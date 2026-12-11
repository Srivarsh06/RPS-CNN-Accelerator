# Improving accuracy (December 4, 2026)

The INT8 model went from **191/216 (88.43%) to 203/216 (93.98%)** on the test set. Only the
training changed, so the architecture, RTL, latency (20,593 cycles) and ROM format are unchanged.
Regenerating the ROMs (`quantize.py`, `export_mem.py`, `export_c_model.py`) was enough.

## How the recipe was chosen

Training recipes were compared with 4-fold cross-validation on the **training set only**. Each
class's (contiguous) index range was split into 4 chunks, so Roboflow copies of one photo mostly
stay in the same fold. Each recipe ran 2 seeds × 4 folds. The test set was used once, on the
final model.

| Recipe (architecture fixed at conv 4/8, 1,492 parameters) | CV accuracy |
|---|---|
| original: flip, ±3 px shift, brightness/contrast, 150 epochs | 86.2% |
| original, 300 epochs | 85.7% |
| + rotation ±15°, scale ±10% | 86.6% |
| + rotation/scale, label smoothing 0.1 | 88.0% |
| + rotation/scale, 300 epochs | 88.6% |
| + rotation ±30°, vertical flip, 300 epochs | 87.8% |
| + rotation/scale, 300 epochs, no weight decay, less jitter | 87.6% |
| **+ rotation/scale, label smoothing 0.1, 300 epochs (adopted)** | **89.7%** |

Run-to-run standard deviation is about 3-4 points, so only the larger differences mean much.
Geometric augmentation plus label smoothing was the consistent winner.

## Final model (same architecture)

| | Before | After |
|---|---|---|
| FP32 test | 190/216 (87.96%) | 200/216 (92.59%) |
| INT8 test (hardware) | 191/216 (88.43%) | **203/216 (93.98%)**, measured on the board, 216/216 logits bit-exact |
| FP32/INT8 agreement | 215/216 | 213/216 |

INT8 confusion matrix (rows true, columns predicted):

| | rock | paper | scissors | none |
|---|---:|---:|---:|---:|
| rock | 50 | 2 | 2 | 0 |
| paper | 6 | 39 | 3 | 0 |
| scissors | 0 | 0 | 60 | 0 |
| none | 0 | 0 | 0 | 54 |

Scissors and "none" are now perfect; the remaining errors are mostly paper read as rock.

## The next step needs hardware: a wider network

Same recipe and cross-validation, wider convolutions (the layer structure is unchanged):

| conv1 / conv2 channels | Parameters | CV accuracy |
|---|---|---|
| 4 / 8 (current hardware) | 1,492 | 89.7% |
| 8 / 8 | 1,820 | 90.6% |
| 8 / 16 | 3,556 | 91.1% |
| 16 / 32 | 9,412 | 93.6% |

The RTL now takes the widths as parameters (`CONV1_CHANNELS`, `CONV2_CHANNELS`, multiples of 4)
and the hardware runs **8/16**. With the same 4 lanes, latency grows with the MAC count: 4/8 is
82,224 MACs and 20,593 cycles; 8/16 is 261,792 MACs and 65,485 cycles (0.65 ms, 3.2x); 16/32
would be 912,960 MACs, about 228k cycles (2.3 ms). All are well under a 30 frames/s camera's 33 ms
and the UART's 90 ms per image. More lanes would cut the latency.

On the cross-scene webcam data, wider networks did not help (they memorized backgrounds). Trained
for one fixed play setup, they did: see [webcam.md](webcam.md#what-worked).
