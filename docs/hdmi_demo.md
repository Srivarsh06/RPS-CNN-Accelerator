# HDMI board demo

`hdmi_demo_top` runs the full CNN (`full_cnn`, Milestone 4A) on the Urbana board and shows the result over HDMI with the ECE 385 Lab 7 video pipeline: Clocking Wizard → raster timing → RealDigital VGA-to-HDMI encoder. It is the default synthesis top of the generated Vivado project.

## Using it

| Control | Function |
| --- | --- |
| SW2–SW0 | Select exported image 0–7. The CNN runs automatically on every change. |
| BTN0 (J2) | Reset. The CNN runs on the current selection when released. |
| BTN1 (J1) | Re-run the current image. |

| Output | Shows |
| --- | --- |
| HDMI, 640×480 @ 60 Hz | The 32×32 grayscale image at 8× (256×256), a "RPS-CNN" title, and one row per class. The predicted class is filled green. The true class from the manifest is outlined in yellow. |
| HEX A | Image ID, then the predicted class letter: `r` rock, `P` paper, `S` scissors, `n` none. `----` before the first result. |
| HEX B | Inference latency in cycles, hex. `5071` = 20,593 cycles = 205.93 µs at 100 MHz. |
| LED3–LED0 | Predicted class, one-hot (LED0 rock … LED3 none) |
| LED14, LED15 | Result valid, CNN busy |

Expected results for the eight exported images, from `mem/milestone_2a/expected_prediction.mem` and the manifest labels:

| Image | True class | Prediction | On screen |
| ---: | --- | --- | --- |
| 0 | rock | rock | green ROCK, outlined |
| 1 | paper | paper | green PAPER, outlined |
| 2 | scissors | scissors | green SCISSORS, outlined |
| 3 | none | none | green NONE, outlined |
| 4 | rock | paper | green PAPER, ROCK outlined |
| 5 | paper | rock | green ROCK, PAPER outlined |
| 6 | rock | rock | green ROCK, outlined (the FP32 model said none) |
| 7 | rock | rock | green ROCK, outlined |

Images 4–5 are the INT8 model's misclassification examples; image 6 is where the INT8 and
FP32 models disagree. (Retrained model, see [accuracy.md](accuracy.md); the previous model's
images 6–7 were scissors.)

## Structure

| Module | Clock | Role |
| --- | --- | --- |
| `rtl/board/hdmi_demo_top.sv` | all | Board top: clocking, resets, the CNN, displays, clock crossing, HDMI encoder |
| `rtl/demo_control.sv` | 100 MHz | Synchronizes the switches and button and issues `full_cnn` starts. Latches the result with the image ID it belongs to. |
| `rtl/video_overlay.sv` | 25 MHz | 800×525 raster timing, grayscale image ROM, built-in 5×7 font, overlay colors. Two-cycle pipeline. |
| `third_party/realdigital_hdmi_tx/` | 25/125 MHz | RealDigital `hdmi_tx_v1_0` (BSD 3-Clause), the core behind Lab 7's `hdmi_tx_0` IP, instantiated as plain Verilog with 8-bit color |
| `clk_wiz_0` (generated) | | MMCM: 100 MHz in → 25 MHz pixel, 125 MHz TMDS serializer, 100 MHz CNN |

`hdmi_demo_top` lives in `rtl/board/` because `clk_wiz_0` exists only in the Vivado project. The standalone Verilator and XSim runners compile `rtl/*.sv` only.

**Clocking.** The CNN runs from the MMCM's 100 MHz output, not directly from the board pin, so all three clocks are derived from the one clock that `clk_wiz_0` constrains on `Clk`. The pin file therefore has no `create_clock`; a second definition on `Clk` overrides the IP's clock. The CNN domain is held in reset until the MMCM locks. The MMCM reset is tied off, so BTN0 doesn't make the monitor re-sync.

**Clock crossing.** The result (`valid`, image ID, prediction: 6 bits) changes once per inference. A two-flop `ASYNC_REG` synchronizer brings it into the pixel domain, with a false path to the first stage. A one-frame mix of old and new bits during an update is invisible. Ground truth is looked up in the pixel domain from the synchronized ID.

**Video.** Stage 0 holds the raster counters and addresses the grayscale ROM as `{image_id, row, col}`, the manifest's `image_id*1024 + row*32 + col`. Stage 1 aligns position, sync and the ROM byte. Stage 2 registers sync and 24-bit color for the encoder. Sync is active low: hsync on pixels 656–751, vsync on lines 490–491.

## Verification

| Testbench | Simulation set | Checks |
| --- | --- | --- |
| `tb_video_overlay` | `sim_video` | One full frame: 307,200 active pixels, 525 hsync pulses, all 65,536 image pixels against `images_gray.mem`, and 8 spot checks of the predicted fill, true-class outline, row text, title, and background (image 5: true paper, predicted rock) |
| `tb_demo_control` | `sim_demo_control` | `demo_control` driving the real `full_cnn`: auto-run after reset, all eight images by switch against `expected_prediction.mem` at 20,593 cycles each, a button re-run, a switch change mid-inference settling on the final selection with no extra run, and no start issued while busy |

Both pass in Vivado XSim 2022.2, standalone (`sim_xsim.bat`) and inside the generated project.

## Implementation (XC7S50, Vivado 2022.2)

| LUTs | FFs | Block RAM tiles | DSP48E1 | MMCM | Bonded IOB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,385 (4.2%) | 1,039 (1.6%) | 5.5 (7.3%) | 2 | 1 | 54 |

| Clock | Endpoints | Setup WNS | Requirement |
| --- | ---: | ---: | ---: |
| `clk_out3` (CNN, 100 MHz) | 1,924 | +1.468 ns | 10 ns |
| `clk_out1` (pixel, 25 MHz) | 375 | +29.05 ns | 40 ns |
| CNN → pixel | 6 | false path | |

Worst hold slack is +0.120 ns. `check_timing` reports zero unclocked registers and zero unconstrained internal endpoints. The four ports without output delay are the TMDS pairs, driven directly by the OSERDESE2 serializers as in Lab 7. Reports: `docs/hdmi_demo_timing.txt`, `docs/hdmi_demo_utilization.txt`.

On the board, the monitor displayed the overlay and the switch settings produced the expected results (checked by eye, December 4, 2026).
