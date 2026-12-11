# RPS-CNN: FPGA Rock-Paper-Scissors Accelerator (ECE 385)

Rohan Kohli, Srivarsh Gudlavalleti. Target: Real Digital Urbana (Spartan-7 XC7S50).

## Layout
```
python/prep_data.py   build 32x32 grayscale dataset (rock/paper/scissors/none)
python/train.py       train float32 CNN, report test accuracy + confusion matrix
python/evaluate.py    re-check the saved model + dataset split without retraining
python/gen_selftest.py  test vectors + golden answers for the on-board self-test -> mem/
python/quantize.py    calibrate the saved checkpoint on training images and score INT8
python/int8_reference.py   integer CNN with hardware rounding and stage tensors
python/export_mem.py  export packed FPGA ROMs and golden vectors -> mem/milestone_2a/
python/test_milestone_2a.py  arithmetic tests and independent ROM decoding and replay
python/export_c_model.py  model + demo images as a C header for the MicroBlaze baseline
python/fpga_client.py  laptop side of the MicroBlaze system (send photos, baseline, eval, game)
python/webcam_preview.py  live webcam view of the CNN input and INT8 reference prediction (no board);
                      --collect NAME records labeled 32x32 frames into python/data/webcam/
python/webcam_game.py  play RPS vs the FPGA from the webcam (--offline: simulated FPGA, no board)
python/rps_game.py    Python port of the FPGA's strategy (main.c), tested by test_rps_game.py
python/prep_webcam.py  webcam sessions -> data/webcam32.npz, train/test split by session
python/rps_data.py    training data shared by train/quantize/export/evaluate (original + webcam)
                      See docs/webcam.md for the webcam workflow.
rtl/                  SystemVerilog (mac_lane, mac_engine, inference_ctrl stub, cycle_counter,
                      selftest_top + seg_display for the on-board MAC self-test,
                      demo_control + video_overlay for the HDMI demo,
                      cnn_upload_system: AXI4-Lite CNN peripheral with an uploaded image)
rtl/board/            mb_cnn_top (MicroBlaze system, default) and hdmi_demo_top
                      (need the Vivado project's clk_wiz_0 / mb_block)
sw/rps_app/src/       MicroBlaze C application: UART protocol, CNN driver, software
                      baseline, rock-paper-scissors predictor
scripts/              mb_block.tcl (block design), build_mb.tcl, build_sw.tcl, run_sw.tcl
third_party/          RealDigital hdmi_tx encoder (BSD 3-Clause), as used in Lab 7
tb/                   self-checking testbenches
mem/                  MAC self-test ROMs and Milestone 2A model, image, and golden ROMs
constraints/          Urbana .xdc: MicroBlaze system (default), HDMI demo, MAC self-test
docs/                 notes, synthesis reports
create_vivado_project.tcl   builds vivado/rps_cnn.xpr (XC7S50)
sim.sh / sim_xsim.bat       run the standalone RTL regressions (Verilator / XSim)
```

## Running
**Vivado (simulation + synthesis).** Generate the project once per checkout. From the repository root with Vivado 2022.2 on your PATH, run:

```sh
vivado -mode batch -source create_vivado_project.tcl
```

From the Vivado Tcl console, you can also run `source create_vivado_project.tcl` from the repository root.
Open the generated `vivado/rps_cnn.xpr` in Vivado 2022.2 and reopen it normally in later sessions.
Regenerate it when the project generator changes the source filesets or settings, or when the local project is missing.
Edits to RTL already included in the project are picked up from the source files.
- Simulation: Make a simulation set active in the Sources panel, then run behavioral simulation.
  - `sim_1` (MAC unit test) prints `PASS: mac_engine matched reference on 50 trials x 4 lanes`.
  - `sim_selftest` runs the whole board self-test twice, as built (PASS) and with an injected bit
    flip (FAIL), and prints `PASS: self-test passes on correct hardware and catches the injected fault`.
  - `sim_conv1_pool1` checks the standalone Conv1 and Pool1 datapath against all eight exported images.
  - `sim_two_layer_cnn` checks both convolution and pooling stages. Regenerate the project to add this simulation set.
  - `sim_requantize`, `sim_memory`, `sim_activation`, and `sim_axi` cover the Milestone 2B blocks.
  - `sim_video` checks one full HDMI frame (stored image, and uploaded image in game mode);
    `sim_demo_control` runs the board control logic with the real CNN.
  - `sim_hdmi_top` decodes the HDMI TMDS output of `hdmi_demo_top` back into pixels and compares a whole frame (~15 min).
  - `sim_upload` uploads all eight images over AXI and checks the logits are bit-exact.
- Hardware (default top `mb_cnn_top`): MicroBlaze + UART + CNN + HDMI. Build and run it with the
  scripts, then drive it from the laptop. See [MicroBlaze system](docs/microblaze.md).
- Switch-only HDMI demo instead: set `hdmi_demo_top` as top and make `constrs_hdmi_demo` active.
  SW2-SW0 pick an image; see [HDMI board demo](docs/hdmi_demo.md).
- MAC self-test instead: in Sources, right-click `selftest_top` → Set as Top, and make the
  `constrs_selftest` constraint set active. HEX A shows `PASS`, HEX B the cycle count (`0226` = 550).

**Python.** `pip install numpy torch pillow matplotlib`, then from `python/`:
- `python evaluate.py` scores the saved model (seconds).
- `python train.py` retrains from scratch (minutes on CPU).

## Network (what the RTL has to implement)
```
input 1x32x32 -> conv3x3 1->C1  -> ReLU -> maxpool2 -> C1x15x15
              -> conv3x3 C1->C2 -> ReLU -> maxpool2 -> C2x6x6
              -> FC (C2*36)->4 -> argmax   (0 rock, 1 paper, 2 scissors, 3 none)
```
The channel widths C1/C2 are parameters (`CONV1_CHANNELS`/`CONV2_CHANNELS` in the RTL,
`--widths` in `train.py`); both must be multiples of 4, since the 4 MAC lanes compute four output
channels at a time and each layer runs once per group of four. The hardware now uses **8/16**:
3,556 parameters (80 + 1,168 + 2,308), 65,485 cycles per image (0.65 ms at 100 MHz). The original
design was 4/8: 1,492 parameters, 20,593 cycles. See [docs/webcam.md](docs/webcam.md) for why.

## Status (Week 1)
- [x] Dataset prepared (split by source photo, no leakage)
- [x] Float CNN trained: 88.0% test accuracy (216 held-out images, split by source photo); train 95.0%; "none" class 54/54, rock/paper confusion is the main error
- [x] Saved model re-checked with `evaluate.py`: 87.96% test / 94.97% train, 0 test images duplicated in train
- [x] RTL project skeleton, MAC engine verified in simulation (Vivado xsim, 50 trials x 4 lanes)
- [x] MAC engine synthesizes for XC7S50: 369 LUTs, 128 FFs (~1% of device), see `docs/mac_engine_utilization.txt`
- [x] On-board MAC self-test: 50 trials x 4 lanes checked against Python on the XC7S50; 550 cycles (5.5 us);
      meets 100 MHz with 0.81 ns slack, 566 LUTs / 196 FFs / 1 BRAM (docs/selftest_*.txt)
- [x] Milestone 2A: INT8 quantization, BRAM export, and bit-exact reference
- [x] Milestone 2B: requantization RTL, deployment ROMs, activation BRAM, and standalone AXI4-Lite
- [x] Milestone 3A: standalone Conv1, ReLU, and Pool1 with bit-exact verification
- [x] Milestone 3B: shared two-layer RTL through Pool2 with bit-exact verification
- [x] Milestone 4A: full CNN inference (FC + argmax), bit-exact
- [x] HDMI board demo: Lab 7 video pipeline showing the image and prediction; 100 MHz CNN meets timing (+1.47 ns)
- [x] HDMI demo running on the board with a monitor
- [ ] Subsequent milestones: MicroBlaze + UART live input, game, speed comparison

## Milestone 2A reproduction

From the repository root with Python 3.12 in an active environment:

```sh
python -m pip install numpy==2.3.5
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
cd python
python evaluate.py
cd ..
python python/quantize.py
python python/export_mem.py
python -m unittest discover -s python -p test_milestone_2a.py -v
```

| Metric | Measured result |
| --- | ---: |
| FP32 test accuracy | 200/216 (92.59%) |
| INT8 test accuracy | 203/216 (93.98%), also measured on the board |
| INT8 minus FP32 | +1.39 percentage points |
| Prediction agreement | 213/216 (98.61%) |
| INT8 clipping rate | 0% on the input and Conv2, 2 of 777,600 Conv1 values |

Retrained December 4, 2026 with rotation/scale augmentation, label smoothing, and 300 epochs
(was 191/216 = 88.43% INT8); the architecture and hardware are unchanged. See
[accuracy](docs/accuracy.md).

The eight Python tests include independent decoding of all 20 exported ROMs and
scalar replay of all eight exported images. The model ROMs use 1,550 payload
bytes. The paired INT8 and grayscale image banks use 8,192 bytes each. Golden
simulation fixtures use 247,336 bytes.

The existing Vivado 2022.2 MAC simulation passed 50 trials across four lanes.
The board self-test simulation passed with zero lane errors in 550 cycles and
caught the injected fault with four lane errors. The self-test top synthesized
on the XC7S50 with zero errors or critical warnings.

See [quantization.md](docs/quantization.md) for the arithmetic and address
contract, confusion matrix, ranges, accumulator bounds, and
MicroBlaze register map.

See [Milestone 2B RTL foundations](docs/milestone_2b.md) for interfaces, cycle
timing, verification and synthesis commands, utilization, and Milestone 3A integration.

See [Milestone 3A integration](docs/milestone_3a.md) for the standalone interface,
pipeline, bit-exact verification, and XC7S50 synthesis and routed timing results.

See [Milestone 3B integration](docs/milestone_3b.md) for the two-layer schedule,
Pool2 memory layout, verification, and out-of-context timing.
