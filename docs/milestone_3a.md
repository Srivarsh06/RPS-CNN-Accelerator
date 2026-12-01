# Milestone 3A standalone Conv1, ReLU and Pool1

`conv1_pool1` runs the first convolution and pooling stage for one exported image. It implements the [Milestone 2A arithmetic and memory contract](quantization.md) using the [Milestone 2B RTL blocks](milestone_2b.md). It uses a single clock and has no bus dependency.

## Interface and reset

- Assert `start` for one clock with `image_id[7:0]` stable before the rising edge. With `busy=0` and `rst=0`, IDs 0–7 are accepted on that edge. The controller latches the ID, asserts `busy`, and sets `cycle_count` to zero. An out-of-range ID pulses `error` for one cycle and leaves the previous count and memory intact.
- Requests sampled while `busy=1` are ignored, including on the last write edge. A level held through a later idle sampling edge is a new request. The first edge after completion can accept another inference.
- `done` pulses for one cycle after the edge that commits the final Pool1 byte. `busy` deasserts on the same edge, and `cycle_count` holds the elapsed clocks since acceptance until the next valid start or reset. Successful transactions leave `error` low.
- `rst` is active high and synchronous. Its sampling edge aborts the current inference, suppresses a pending BRAM write, clears status and the count, and invalidates the pipelines. The BRAM retains previously committed bytes. After an abort, run a full inference to obtain a complete result.
- The activation read port samples `activation_read_addr` on a rising edge with `activation_read_en` high. The result appears just after that edge and holds on disabled reads. Read a completed result after `done` and before the next inference overwrites it. For concurrent reads of initialized locations, the caller must avoid same-address read/write collisions.

## Controller and memory

The state machine waits for a command in `IDLE`, sends one synchronous image and weight request per clock in `ISSUE`, and waits for the final BRAM write in `DRAIN`. A raster walk over the 15×15 pool tiles drives the convolution order. Within a tile, `position` selects top-left, top-right, bottom-left, then bottom-right. For its two-bit position `p` and kernel coordinates `ky,kx` in 0–2, the addresses are

```text
tile_index  = pool_row * 15 + pool_col
conv_row    = 2 * pool_row + (p >> 1)
conv_col    = 2 * pool_col + (p & 1)
image_addr  = image_id * 1024 + (conv_row + ky) * 32 + conv_col + kx
weight_addr = ky * 3 + kx
bias_addr   = lane
pool_addr   = lane * 225 + tile_index
```

Each tap broadcasts one signed image byte to four lanes. The Conv1 weight ROM supplies one packed word with all four signed lane weights. The requantization pair is loaded on acceptance and remains stable throughout the transaction. A four-register snapshot stores the raw accumulators while one bias add and the requantizer serialize them in lane order. The tile, position, and lane tags travel with the serialized values.

The ReLU result at position 0 overwrites the previous maximum for that lane. Positions 1 and 2 update it, and position 3 writes the maximum including the current result. This stores four running maxima in registers and avoids an unpooled feature-map buffer. The shared 2,048×8 activation RAM uses one RAMB18E1. Each inference writes all 900 Pool1 bytes at 0–899. The INT8 image bank uses two RAMB36E1 primitives. The small Conv1 parameter tables use logic, and only the selected Conv1 constants contribute to this netlist. The grayscale port is tied off.

## Pipeline timing and performance

For a tap requested at edge N, the ROM data registers update at N and the MAC input registers sample the data at N+1. At N+2 the MAC consumes the tap, with clear asserted on tap 0. The snapshot uses one more edge after tap 8 so it reads the completed accumulation. On the same edge, the MAC can clear with the next position’s first tap.

After a snapshot at edge S, lane 0–3 bias reads start at S+1 through S+4. Each sum is registered one edge after its bias read, and the requantizer accepts it the following edge. Its output is valid three edges after acceptance. The pooling logic consumes each output on the next edge. The four serialized samples finish feeding requantization before the next snapshot, which arrives nine clocks after S. The controller can request taps during bias reads, requantization and writes.

Vivado XSim measured **8,113 clocks per image** from acceptance to the final Pool1 write, including every Conv1 result. At a 100 MHz clock this is **81.13 µs**. The 8,100 ROM requests occur on edges 1–8,100, and the 8,100 MAC issue edges occupy edges 3–8,102. The final snapshot is at edge 8,103, and the last four BRAM writes occur on edges 8,110–8,113. There are no inter-position MAC stalls. The difference from the ideal MAC issue count is 13 clocks (0.16%), comprising two clocks before MAC issue and eleven after the last consumed tap.

## Verification and reproduction

From the repository root, run `sim_xsim.bat` with Vivado 2022.2 or `bash sim.sh` with Verilator 5 and a C++20 compiler. In the Vivado project, activate `sim_conv1_pool1`. Regenerate the project with `vivado -mode batch -source create_vivado_project.tcl` if needed. The four golden Conv1 fixtures are explicitly simulation-only. The board self-test remains the default board synthesis top.

XSim matched 28,800 values at each of the raw, bias-added, signed requantized, and ReLU boundaries and all 7,200 Pool1 bytes across IDs 0–7. The raw reference is the exported bias-added accumulator minus the exported channel bias. A simulation-only requantizer copy exposes the signed boundary before ReLU. The test indexes the image-major, channel-major golden tensors using the RTL tags, observes actual BRAM writes, checks address bounds and uniqueness, and reads back every pooled byte for the eight golden runs. It also tests immediate restart, repeated IDs, valid and invalid requests while busy, idle IDs 8 and 255, and resets during issue and immediately before the last write. A timeout covers failure to complete.

The six existing XSim tests and the eight Milestone 2A Python tests passed. The 3,630 requantization-vector fixture check passed, a fresh export matched all 22 committed export files, and all five Milestone 2B out-of-context synthesis runs completed.

## XC7S50 synthesis and routing

Run `vivado -mode batch -source scripts/synth_milestone_3a.tcl -tclargs -route` for reports and checkpoints under `vivado/milestone_3a_synth/`. Omit `-tclargs -route` for synthesis only. The standalone target is `xc7s50csga324-1` with a 10 ns clock in Vivado 2022.2.

| Flow | LUTs | FFs | DSP48E1 | RAMB36E1 | RAMB18E1 | Setup WNS | Hold WHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthesis estimate | 633 | 519 | 2 | 2 | 1 | +2.126 ns | +0.253 ns |
| Out-of-context routed | 617 | 519 | 2 | 2 | 1 | +0.844 ns | +0.100 ns |

Both reports show zero failing setup and hold endpoints. All 1,183 routable nets were fully routed with zero routing errors. The worst routed setup path runs from the image ROM's RAMB36E1 output register to a MAC lane accumulator. Both DSP48E1s implement the requantizer multiplier, and the existing four INT8 MACs map to fabric. Vivado reports internal timing for an out-of-context clock with no board pin delays or physical clock source. Board-level timing and hardware validation remain future work.

## Conv2 extension

Reuse the four-lane MAC, parameter ROM ports, bias serializer, tagged requantizer and per-lane pooling maxima. Add a layer scheduler and source selection so Conv2 taps read Pool1 through the activation BRAM port. Conv2 needs 36 taps per output position and two groups of four output channels. Select weight addresses with `group * 36 + (ic * 3 + ky) * 3 + kx`, and select bias and output channel using `group * 4 + lane`. Load the Conv2 requantization pair. Pool the first 12×12 positions of the 13×13 convolution output in a 6×6 tile raster with floor sizing. Handle the trailing row and column separately if full Conv2 intermediate traces are required. Route the writes to `900 + channel * 36 + tile_index`. The separate BRAM ports and disjoint regions allow simultaneous Pool1 reads and Pool2 writes. Extend the tags and scoreboards to verify both output groups and the next layer’s tensor ordering.
