# MicroBlaze system (`mb_cnn_top`)

The laptop sends any photo over the USB UART. MicroBlaze converts it to INT8, loads it into the
accelerator, runs the CNN, and replies with the prediction and logits. The HDMI screen shows the
uploaded image with the predicted class. The same system runs the software baseline (the CNN in C
on MicroBlaze) and the rock-paper-scissors game against the FPGA.

```
 laptop ──USB UART 115200──► AXI UARTLite ─┐
 python/fpga_client.py                     │      MicroBlaze (100 MHz, 128 KB local memory)
                                           ├── AXI ──┬── axi_timer (cycle timing)
                                           │         ├── game GPIO (24 bit) ───────────┐
                                           │         └── cnn_axi 0x44A0_0000 ──► cnn_upload_system
                                           │                                             │  CNN core (ID 0-7 ROM, ID 8 uploaded)
                                           │                                             │  INT8 window 0x400, gray window 0x800
                                           │                                             ▼
 monitor ◄── HDMI ◄── hdmi_tx ◄── video_overlay (25 MHz) ◄── result, uploaded gray image, game word
```

## Build and run

From the repository root, with Vivado/Vitis 2022.2. In PowerShell, first run
`Remove-Item Env:NoDefaultCurrentDirectoryInExePath` if it is set, or xsim and xsct fail to start tools.

```
vivado -mode batch -source create_vivado_project.tcl     # project with the block design
vivado -mode batch -source scripts/build_mb.tcl          # bitstream + vivado/mb_cnn_top.xsa
xsct scripts/build_sw.tcl                                 # Vitis platform + app (Release, -O2)
xsct scripts/run_sw.tcl                                   # program FPGA, download and run the ELF
```

(`xsct` is `C:\Xilinx\Vitis\2022.2\bin\xsct.bat`.) In the Vitis GUI instead: create a platform
from `vivado/mb_cnn_top.xsa`, an empty C application, and import `sw/rps_app/src`.

Then, from `python/` (`pip install pyserial`):

```
python fpga_client.py ping
python fpga_client.py classify my_hand.jpg
python fpga_client.py baseline
python fpga_client.py eval
python fpga_client.py game
```

## Address map (`scripts/mb_block.tcl`)

| Address | Size | Block |
|---|---|---|
| 0x0000_0000 | 128 KB | local memory (code, data, model weights) |
| 0x4000_0000 | 64 KB | game GPIO (24-bit output to the HDMI overlay) |
| 0x4060_0000 | 64 KB | AXI UARTLite, 115200 8N1 |
| 0x41C0_0000 | 64 KB | AXI timer |
| 0x44A0_0000 | 4 KB | `cnn_upload_system` (SystemVerilog, outside the block design) |

CNN registers: 0x00 control (1 = start), 0x04 status (busy, done, error; write 2 to clear done),
0x08 image ID (0-7 stored, 8 uploaded), 0x0C prediction, 0x10-0x1C logits, 0x20 cycle count,
0x400-0x7FF uploaded INT8 image, 0x800-0xBFF uploaded grayscale image (for the display).
Window writes while the CNN is busy get SLVERR.

## UART protocol (`sw/rps_app/src/main.c`)

| Send | Reply |
|---|---|
| `P` | `OK RPS-CNN` |
| `I` + 1024 gray bytes | `R 8 pred l0 l1 l2 l3 cycles` |
| `S` + id byte (0-7) | `R id pred l0 l1 l2 l3 cycles` |
| `B` + id byte (0-7, 8 = last upload) | `B id sw_pred hw_pred match sw_cycles hw_cycles cnn_cycles` |
| `N` | `OK NEW` (new game) |
| `M` + mode byte (0 predict, 1 read hand) | `OK MODE m` (kept across new games, 0 after reset) |
| `G` + 1024 gray bytes | `G player fpga outcome player_score fpga_score predicted` |
| `Q` + 128 bytes (black/white image, 8 pixels per byte, first pixel in bit 7) | same as `G` |
| `X` | `OK EXIT` |

## The game

Before it reads the player's image, MicroBlaze commits to a move. It predicts the player's next
move from their history, using a second-order Markov model (the last two moves), then first
order, then overall frequency, then random. It plays the move that beats that prediction. The
counts are halved whenever one reaches 16, so the model keeps up with a player who changes
strategy. The CNN then classifies the hand ("none" counts as no hand: no score, not learned).
The HDMI title shows the outcome, and two lines below show each side's move and score.

**Read-hand mode** (`M` 1; `webcam_game.py --read-hand` or the `h` key, `fpga_client.py game
--read-hand`): the board still computes the prediction, but once the CNN has classified the hand
it plays the move that beats it instead, so it wins every round the CNN reads correctly. The
Markov model keeps learning, and with no hand it keeps the predicted move. The reply comes just
as fast as in the fair mode: the only work after the image arrives is the same 0.65 ms
inference.

**Round latency.** After "shoot!", `webcam_game.py` waits `--capture-delay` (default 0.12 s,
was 0.2 s) for the hand to land, takes the newest camera frame (buffer of one), and uploads it.
The skin-mask input is only 0 or 255, so it goes as a `Q` round: 128 bytes, about 11 ms at
115200 baud instead of 89 ms for `G`, and the board unpacks it to the same 1024 pixels. The
FPGA's move appears roughly 0.15 s after "shoot!" (it was about 0.3 s). Raise `--capture-delay`
if moving hands get misread.
`predicted` in the `G` reply is then the hand it read, so the laptop's "it expected" line stays
consistent with the move it played.

## Results
Measured on the Urbana board on December 4, 2026 (`mb_cnn_top`, all clocks 100 MHz):

| Test | Result |
|---|---|
| `fpga_client.py stored` | images 0-7 predict as in simulation (`expected_prediction.mem`) |
| `fpga_client.py eval` (all 216 test images uploaded over UART) | **191/216 = 88.43%** (original model), the INT8 model's accuracy; **216/216** logit sets bit-identical to the reference. Retrained model: **203/216 = 93.98%**, 216/216 bit-exact ([accuracy.md](accuracy.md)). 8/16 wall model: **210/216 = 97.22%**, 216/216 bit-exact; webcam wall test session **404/440 = 91.82%**, 440/440 bit-exact ([webcam.md](webcam.md#what-worked)) |
| `fpga_client.py classify` on resized RGB JPEGs | classified, logits identical to the reference |
| `fpga_client.py baseline` | software 1,129,608 cycles (**11.30 ms**) vs accelerator 20,625 cycles (**0.206 ms**): **54.8x faster**, identical logits (and both equal the golden logits). Retrained model: 10.93 ms vs 0.206 ms, 53.0x. 8/16 network: software 2,870,412 cycles (28.70 ms) vs accelerator 65,514 cycles (0.655 ms), 43.8x |
| `fpga_client.py game` | FPGA switched to the counter-move after two repeats of the same hand |

- The software baseline is `sw/rps_app/src/cnn_sw.c`, compiled at -O2 with the MicroBlaze hardware
  multiplier, barrel shifter and pattern-compare instructions enabled, running from local memory.
  The 64-bit requantization product is done in software (`__muldi3`), as the 32-bit MicroBlaze has
  no 64-bit multiply.
- The accelerator time is measured by software with the AXI timer, from the start write until the
  status poll sees DONE, so it includes AXI and polling overhead (about 30 cycles). The 4/8 core
  takes 20,593 cycles and the 8/16 core 65,485. The register at 0x20 reads one more (20,594 and
  65,486) because it also counts the start handshake.
- Image upload time is dominated by the UART: 1 KB at 115200 baud is about 90 ms per image.

Build: WNS +1.139 ns, WHS +0.013 ns, no critical warnings; 3,777 LUTs (11.6%), 3,419 FFs,
38.5 BRAM tiles (32 of them the 128 KB MicroBlaze memory), 5 DSPs (2 CNN, 3 MicroBlaze multiplier). Reports:
[timing](mb_cnn_timing.txt), [utilization](mb_cnn_utilization.txt).

## Camera (stretch goal, not built: no camera hardware yet)

Everything after "a 32x32 grayscale image arrives" already exists: the INT8 upload window and
ID 8 in the CNN, and the grayscale display window. A camera only has to fill those two windows.

- **Hardware:** an OV7670 module (about $5-10) on a PMOD/header: 8-bit data, PCLK, HREF, VSYNC,
  XCLK (24 MHz from the clk_wiz), and SCCB (I2C) for configuration. Configure it for QCIF/QVGA
  YUV and keep only the Y (luma) byte, which is already grayscale.
- **RTL:** a capture block in the PCLK domain that box-averages the frame down to 32x32 (the same
  BOX filter as `prep_data.py`) and writes through a dual-clock RAM, like the gray window. A
  "capture" register bit tells MicroBlaze a new frame is ready; MicroBlaze (or a small FSM)
  quantizes it and runs ID 8. At 30 frames/s with 0.65 ms per inference, the CNN is never the bottleneck.
- **SCCB setup** from MicroBlaze with an AXI IIC block (about 20 register writes from the OV7670
  datasheet), or a small ROM-driven FSM.
- **Model:** the training photos are green-screen hand photos. Camera frames will look different
  (background, lighting, framing), so expect to collect a few hundred frames per class with the
  camera itself and fine-tune (`train.py`, then `quantize.py` / `export_mem.py`). The ROM format
  does not change.
- **Until then:** `fpga_client.py classify` sends photos taken with any phone or laptop camera,
  and the game takes file paths, so the whole camera-to-HDMI flow can be shown with the laptop as
  the camera. The laptop webcam route (live preview, collecting webcam training data, retraining)
  is in [webcam.md](webcam.md).
