# Milestone 4A — Standalone CNN inference

The `full_cnn` top runs Conv1, ReLU, Pool1, Conv2, ReLU, Pool2, FC, and argmax after one accepted command. The shared controller retains the Milestone 3B convolution schedule, including the discarded Conv2 border samples. It instantiates one four-lane MAC engine, one signed bias adder and serializer, one requantizer, one banked parameter-ROM interface, and one 2,048 × 8 activation BRAM. The default `conv1_pool1` and the `two_layer_cnn` tops retain their original schedules and activation readback behavior.

## FC address schedule and arithmetic

Pool2 occupies BRAM addresses 900–1187 in channel-major order. On FC tap `t = channel * 36 + row * 6 + column`, the controller reads BRAM address `900 + t` and FC weight word `t` using parameter-ROM bank 2. A word packs the four signed INT8 weights in class order, with class 0 in bits 31:24 and class 3 in bits 7:0. The single signed INT8 activation feeds all four MAC lanes. FC and argmax leave both pooled regions intact.

The BRAM and ROM read on edge `N`. Edge `N+1` registers their data and the valid, first-tap, and last-tap flags. The MAC consumes the registered tap on edge `N+2`. The first valid tap loads its signed 16-bit product, sign-extended to 32 bits. The remaining 287 taps accumulate the sign-extended products in 32 bits. An edge after the last tap reaches the MAC, the shared snapshot captures all four raw accumulators.

The shared bias serializer reads FC bias indices 0–3 once each. The signed 32-bit adder forms each logit and routes it to its class register, bypassing convolution requantization and ReLU. The frozen export fits the signed INT32 sum. Logits stay in the Milestone 2A common scale of `0.000344848824530936` per integer unit. The hardware publishes these integers directly.

The combinational argmax compares signed INT32 scores in parallel. Each pairwise comparison favors the lower index on equality, so argmax returns the first maximum even for entirely negative logits, as the Python reference does. The classes are 0 rock, 1 paper, 2 scissors, and 3 none.

## Standalone command and result interface

| Port | Direction and format | Meaning |
| --- | --- | --- |
| `clk`, `rst` | Inputs, 1 bit each | Rising-edge clock and synchronous active-high reset |
| `start` | Input, 1 bit | Command sampled on an idle rising edge |
| `image_id` | Input, unsigned 8-bit | Exported image ID, 0–7 |
| `busy` | Output, 1 bit | Inference active from acceptance through the final comparison |
| `done` | Output, 1 bit | One-cycle successful completion pulse |
| `error` | Output, 1 bit | One-cycle invalid-ID rejection pulse on an idle command |
| `prediction` | Output, unsigned 2-bit | Winning class |
| `logit[0:3]` | Output, four signed 32-bit words | Published logits in class order |
| `cycle_count` | Output, unsigned 32-bit | Published hardware inference latency |

A valid idle start latches the ID and asserts `busy`. Requests sampled while busy are ignored, including on the completion edge. An invalid idle ID asserts `error` and keeps the last completed results. At completion, the core publishes prediction, all four logits, and the count on the same edge that deasserts `busy` and asserts `done`. The first rising edge after completion can accept another command. The output tuple stays stable during the next inference until it completes. Reset takes priority, cancels work, suppresses a pending BRAM write, and clears status and the output tuple. The BRAM retains bytes already written, and the next successful inference refreshes both pooled regions.

## Cycle count and latency

The acceptance edge is edge 0. The count is the number of rising edges after acceptance through and including the edge that asserts `done`. It excludes idle time and host transaction latency.

| Phase | Edges after acceptance | Cycles | Four-lane MAC issue efficiency |
| --- | ---: | ---: | ---: |
| Conv1 through final Pool1 write | 1–8,113 | 8,113 | 8,100 / 8,113 = 99.840% |
| Conv1 to Conv2 transition | 8,114 | 1 | Loads Conv2 requantization parameters |
| Conv2 through final Pool2 write | 8,115–20,295 | 12,181 | 12,168 / 12,181 = 99.893% |
| FC through the fourth registered logit | 20,296–20,592 | 297 | 288 / 297 = 96.970% |
| Argmax and publication | 20,593 | 1 | |
| Total | 1–20,593 | **20,593** | **20,556 / 20,593 = 99.820%** |

FC reads occupy edges 20,296–20,583. The MAC consumes the taps on edges 20,298–20,585, and the accumulator snapshot captures on 20,586. FC bias reads occupy 20,587–20,590. The four bias sums are registered on 20,588–20,591, then captured in the class registers on 20,589–20,592. Conv2-to-FC and FC-to-argmax require zero additional transition cycles. Latency at 100 MHz is 205.93 µs, 37 cycles above the 20,556-cycle theoretical MAC issue count.

## Verification

The full-network scoreboard matched 28,800 Conv1 values and 10,816 Conv2 values at each of the raw MAC, bias-added, signed requantized, and ReLU boundaries. It also matched 7,200 Pool1 bytes and 2,304 Pool2 bytes at the write port and in post-inference memory. The scoreboard checks the physical BRAM and parameter-ROM addresses, all 288 valid MAC taps and their lane weights per image, first-tap clear, drain before the single FC snapshot, exactly four FC bias reads, and zero FC or argmax BRAM writes. The reference for each raw FC accumulator is the exported logit minus its independently loaded FC bias.

| Exported image | Ground truth | FP32 | RTL and INT8 | Logits in class order |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0 | 0 | 6994, 4250, -253, -29265 |
| 1 | 1 | 1 | 1 | 11723, 18808, 1804, -58160 |
| 2 | 2 | 2 | 2 | 1301, 7274, 27215, -114178 |
| 3 | 3 | 3 | 3 | -3168, -9152, -12451, 22817 |
| 4 | 0 | 1 | 1 | 2261, 9730, 838, -81770 |
| 5 | 1 | 0 | 0 | 27862, 24994, 7109, -145650 |
| 6 | 2 | 0 | 0 | 4089, -114, 1747, -36523 |
| 7 | 2 | 1 | 2 | 7321, 14953, 14968, -81959 |

All 32 raw accumulators, 32 final logits, and eight predictions matched. The images exercised all four winning classes, including the manifest's three INT8 misclassifications (IDs 4–6) and the FP32/INT8 disagreement (ID 7). Command tests cover repeated and consecutive requests, valid and invalid starts while busy, invalid idle IDs, atomic completion, fixed latency, and timeout. Reset tests interrupt both MAC and requantization phases, the final writes of both pooling stages, FC issue, FC bias drain, and argmax, with a complete recovery inference after each. The standalone argmax bench runs 13 vectors, including every winning class, all-negative cases, ties, and both signed INT32 extrema.

| Testbench | Vivado XSim 2022.2 | Verilator 5.020 on WSL |
| --- | --- | --- |
| `tb_mac_engine` | Snapshot launch blocked on the final run and retry | Pass |
| `tb_selftest_top` | Pass | |
| `tb_requantize` | Pass | |
| `tb_model_memories` | Pass | |
| `tb_activation_bram` | Pass | |
| `tb_inference_axi_lite` | Pass | |
| `tb_conv1_pool1` | Pass | |
| `tb_two_layer_cnn` | Pass | Pass |
| `tb_cnn_argmax` | Pass | Pass |
| `tb_full_cnn` | Pass on retry | Pass |

Windows Application Control blocked some XSim snapshot executable launches after successful compilation and elaboration. Windows Code Integrity event 3077 identifies `xsimk.exe` for the MAC and full-network snapshots. The full-network snapshot launched successfully on a later XSim attempt. The MAC bench used Verilator for the final regression. All ten RTL benches passed across the two simulators. Empty cells indicate a simulator was not used for that bench in the final regression.

All eight Python unit tests and the 3,630-vector requantization fixture check passed. The fresh Milestone 2A export matched all 22 frozen files byte for byte. The model, ROMs, and quantization contract are unchanged, including the 191/216 (88.43%) full INT8 test-set result.

Run `bash sim.sh` with Verilator 5 and a C++20 compiler, or `sim_xsim.bat` with Vivado 2022.2. Both runners accept testbench names to run a subset. The generated Vivado project keeps `selftest_top` as its default board synthesis top and adds `sim_cnn_argmax` and `sim_full_cnn`. Project regeneration and reopening confirmed ten golden files in the full test's simulation fileset and zero golden files in the synthesis source set.

## Synthesis and routed timing

Run the out-of-context flow with Vivado 2022.2.

```sh
vivado -mode batch -source scripts/synth_milestone_4a.tcl -tclargs -route
```

The script targets `xc7s50csga324-1` at 100 MHz and writes reports and checkpoints to `vivado/milestone_4a_synth/`. Omit `-tclargs -route` for synthesis alone.

| Flow | LUTs | FFs | DSP48E1 | RAMB36E1 | RAMB18E1 | Setup WNS | Hold WHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthesized | 998 | 918 | 2 | 2 | 3 | +2.056 ns | +0.253 ns |
| Routed | 978 | 918 | 2 | 2 | 3 | +1.276 ns | +0.073 ns |

The router completed 1,683 routable nets with zero routing errors and zero setup or hold violations. The three RAMB18E1s implement the shared activation BRAM and the Conv2 and FC weight banks. The two RAMB36E1s implement the INT8 image bank. The two DSP48E1s belong to the shared requantizer and the four MAC lanes map to logic. The worst setup path still runs from a shared MAC activation register to a lane accumulator (`mac_a_reg[2]` to lane 0 `acc_reg[29]`, 8.702 ns data delay). The worst hold path is in the convolution tag pipeline. The new FC-logit-to-prediction path meets setup with +5.544 ns slack and 4.453 ns data delay. Timing covers internal paths in the 10 ns out-of-context design. Board-level I/O timing, clock distribution, and physical FPGA execution remain unverified.

## Future AXI integration

The existing `inference_axi_lite.sv` commits a start when its independent AW and W requests have arrived, its local busy is clear, and its stored image ID is valid. It then drives a one-cycle `core_start` and a three-bit `core_image_id`. Bind those to `start` and the zero-extended `image_id`, and connect the shared clock, inverted reset, `done`, `error`, `prediction`, and signed `logit[0:3]` to the corresponding wrapper signals. The wrapper currently maintains its own busy and sticky done/error state and rejects invalid IDs before pulsing the core start.

The wrapper samples the core's result pulse on the next rising edge after the core publishes it. It currently has no core cycle-count input and records its locally measured elapsed count. To expose the hardware count at AXI offset `0x20`, add a `core_cycle_count` input and latch it with the other results. Keep the wrapper's results and status observation synchronous with the core. AXI wiring, MicroBlaze, and HDMI integration are outside this milestone.
