# Milestone 3B two-layer CNN

`two_layer_cnn` extends the Milestone 3A controller through Conv2, ReLU, and Pool2. The controller instantiates one four-lane MAC engine, bias adder and serializer, requantizer, four running pool maxima, and one 2,048×8 activation BRAM. It selects image ROM for Conv1 and the BRAM read port for Conv2. The default `conv1_pool1` instance still runs the 8,113-cycle Conv1-only schedule and retains its original port behavior.

## Command and readback

Sample `start` and an eight-bit `image_id` on a rising edge when `busy` is low. IDs 0–7 start a complete two-layer run, latch the ID, and clear `cycle_count`. An invalid idle request pulses `error` for one cycle and keeps the previous count and memory. Starts while busy are ignored. The final Pool2 write edge clears `busy`, pulses `done`, and leaves the elapsed count available. The first edge after completion can accept the next image.

Assert synchronous active-high `rst` to cancel an in-flight command. Reset clears status, the counter, and the pipeline valid bits, and suppresses a pending BRAM write. Committed bytes survive reset. A successful inference refreshes both regions. The integrated controller owns the BRAM read port while busy. With `busy` low, `activation_read_en` samples `activation_read_addr` on the rising edge and the result appears after that edge. Use initialized addresses and read the completed tensors before launching the next image.

## Conv2 addresses and pooling

Conv2 applies a valid 3×3 kernel to Pool1's 4×15×15 bytes. Each of the 13×13 output positions uses 36 taps across four input channels. Group 0 computes output channels 0–3 and group 1 computes channels 4–7. The four lanes read one packed weight word per tap, with lane 0 in bits 31:24 and lane 3 in bits 7:0.

```text
tap             = (ic * 3 + ky) * 3 + kx
pool1_read_addr = ic * 225 + (row + ky) * 15 + col + kx
weight_addr     = group * 36 + tap
output_channel  = group * 4 + lane
bias_addr       = output_channel
pool2_write_addr = 900 + output_channel * 36 + pool_row * 6 + pool_col
```

Each group first processes the right column at rows 0–11, then the bottom row at columns 0–12. All 25 border positions per group pass through accumulation, bias, requantization, and ReLU. The border tag keeps these results out of the running maxima and BRAM writes. The remaining 144 positions run in a 6×6 tile raster, with top-left, top-right, bottom-left, and bottom-right order within each tile. Each lane starts its maximum on the first position and writes it on the fourth. This yields floor-sized 8×6×6 Pool2 and puts the final pooled byte at the end of the pipeline.

| Activation BRAM region | Addresses | Channel stride |
| --- | --- | ---: |
| Pool1, 4×15×15 | 0–899 | 225 bytes |
| Pool2, 8×6×6 | 900–1187 | 36 bytes |
| Unallocated | 1188–2047 | |

Both regions are channel-major raster order. Conv2 reads exclusively from Pool1 and writes exclusively to Pool2, so the read and write ports can run concurrently on the same physical memory.

## Cycle schedule

For a request at edge `N`, the synchronous activation and weight outputs are registered into the MAC inputs at `N+1` and consumed at `N+2`. The first tap clears all four lanes while loading the first product. One edge after the final consumed tap, the snapshot captures all four raw accumulators. Four consecutive synchronous bias reads feed one add per lane, followed by the existing four-stage requantizer. Layer, group, border, tile, position, and lane tags keep outputs aligned through pooling. The 9- and 36-clock tap sequences leave time to serialize all four lanes between snapshots.

| Phase | Edges after acceptance | Cycles | Four-lane MAC issue / phase |
| --- | --- | ---: | ---: |
| Conv1 to final Pool1 write | 1–8113 | 8,113 | 8,100 / 8,113 = 99.840% |
| Load Conv2 multiplier and shift | 8114 | 1 | |
| Conv2 to final Pool2 write | 8115–20295 | 12,181 | 12,168 / 12,181 = 99.893% |
| Overall | 1–20295 | 20,295 | 20,268 / 20,295 = 99.867% |

End-to-end latency is 202.95 µs at 100 MHz. Conv2 requests are contiguous on edges 8115–20282 and the MAC consumes them on edges 8117–20284. Its 12,181 clocks are 13 above the full-tensor ideal of `2 × 169 × 36 = 12,168` issue clocks. Two clocks fill the input pipeline and eleven follow the last consumed tap. Conv2 computes both groups and every border position.

## Verification

Run `sim_xsim.bat` with Vivado 2022.2 or `bash sim.sh` with a compatible Verilator 5 release and a C++20 compiler. `create_vivado_project.tcl` generates the `sim_two_layer_cnn` simulation set with the eight golden tensors marked simulation-only. The board self-test remains the generated project's default synthesis top. The out-of-context flow receives deployment ROMs through `scripts/model_roms.tcl`.

The integrated scoreboard checks unique raw, bias-added, signed requantized, and ReLU samples at every coordinate for both layers. Raw references subtract each channel's independently loaded bias from its exported accumulator. A simulation-only requantizer with ReLU disabled exposes the signed pre-ReLU value. The test checks every Conv2 read request and compares the data and all four weights at the MAC edge two clocks later. It also checks clear, both filter groups, all channels, discarded borders, actual BRAM write bounds and uniqueness, and complete Pool1 and Pool2 readback. Command tests exercise invalid IDs, starts while busy, back-to-back inference, and reset during each convolution, Conv2 requantization, and the pending final write. The last-byte reset test checks that the previous image's byte survives, then runs a clean recovery inference.

Verilator 5.020 matched all eight images. Each of the four convolution boundaries matched 28,800 Conv1 values and 10,816 Conv2 values, including 1,600 Conv2 border outputs. All 7,200 Pool1 bytes and 2,304 Pool2 bytes matched at the write port and in readback. All command, reset, and latency checks passed.

All seven pre-existing RTL tests passed in Vivado XSim 2022.2, including the standalone 8,113-cycle Conv1 regression. Windows Application Control blocked launch of the new XSim snapshot's generated executable after compilation and elaboration. The older Verilator 5.020 build reported a lifetime error in the existing board self-test testbench when running the full suite, so the two-layer test was run directly with Verilator. All eight Python tests and the 3,630-vector requantization fixture check passed. A fresh model export matched all 22 frozen files byte for byte. A regenerated Vivado project reopened with the expected simulation fixtures excluded from synthesis.

## XC7S50 synthesis and routing

Run `vivado -mode batch -source scripts/synth_milestone_3b.tcl -tclargs -route` to synthesize and route `two_layer_cnn` on `xc7s50csga324-1` in Vivado 2022.2. The 10 ns clock, utilization and timing reports, route status, and checkpoints are under `vivado/milestone_3b_synth/`. Omit `-tclargs -route` for synthesis alone.

| Flow | LUTs | FFs | DSP48E1 | RAMB36E1 | RAMB18E1 | Setup WNS | Hold WHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthesis estimate | 771 | 571 | 2 | 2 | 2 | +2.221 ns | +0.253 ns |
| Out-of-context routed | 752 | 571 | 2 | 2 | 2 | +1.161 ns | +0.104 ns |

Both reports have zero setup or hold violations. All 1,368 routable nets were fully routed with zero routing errors. The worst routed setup path is from a MAC activation input register to a lane accumulator. Out-of-context timing covers the internal clock paths. Board-level I/O, clock distribution, and hardware validation remain future work.

The routed checkpoint places one RAMB18E1 in the shared activation BRAM and one in the packed Conv2 weight ROM. The INT8 image bank occupies two RAMB36E1s. Both DSP48E1s belong to the shared requantization multiplier, and the four MAC lanes map to logic.

The `conv1_pool1` configuration also met 100 MHz in a separate out-of-context routed regression, with +0.555 ns setup WNS and +0.055 ns hold WHS.

## FC and argmax integration

The next milestone needs to stream 288 channel-major Pool2 bytes from address 900 through the shared MAC, consume 288 packed FC weight words, and add the four signed INT32 FC biases once. Preserve the four full signed INT32 logits, compare them as signed values, and retain the lowest class ID on ties. Add tagged FC scheduling and pipeline drain, define completion and output status for classification, then verify all logits and predicted classes against the exported references. AXI4-Lite, MicroBlaze, and HDMI integration remain later steps.
