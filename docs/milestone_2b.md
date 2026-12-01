# Milestone 2B RTL foundations

The [Milestone 2A contract](quantization.md) and the exported manifest define the arithmetic, class IDs, and memory layout. The interfaces here use a 100 MHz target and the existing four-lane MAC engine.

## Requantization

`requantize` takes a signed INT32 bias-added accumulator, an unsigned 17-bit multiplier (1 through 131071), a six-bit shift (0 through 62), a ReLU enable and `in_valid`. It returns signed INT8 and `out_valid`. There is one input slot per clock and no backpressure.

| Edge relative to an accepted input | Registered operation |
| --- | --- |
| N | Multiply, preserving the exact signed 50-bit product of the INT32 accumulator and zero-prefixed signed 18-bit multiplier |
| N+1 | Take the unsigned 50-bit magnitude and keep the product sign |
| N+2 | Extract the integer magnitude and the half-unit bit with one variable shift |
| N+3 | Round, saturate, apply sign and optional ReLU, and assert `out_valid` |

For a nonzero shift `s`, bit `s-1` in the magnitude decides whether to round upward before restoring the sign. This gives the same result as adding `2**(s-1)` before the right shift, including negative ties. Shift zero keeps the magnitude intact. A magnitude of 127 or greater saturates before the increment. Smaller magnitudes can increment at most to 127, so only the low byte is needed at the final stage. The signed range is -127 to +127, or 0 to +127 with ReLU. Active-high synchronous reset clears all valid bits and discards in-flight samples. Only consume data when `out_valid` is high.

## Memory interfaces

On each enabled port, present an address and enable before rising edge N. Data is available immediately after that edge for a downstream register to sample at N+1. A disabled read holds its previous output. Outputs have meaning only after the first enabled read. The controller provides valid addresses and tracks valid data.

| Module | Ports and layout |
| --- | --- |
| `sync_model_rom` | Parameterized width, depth, initialization filename and inference style. One enabled synchronous read. |
| `image_roms` | Independent INT8 accelerator and unsigned grayscale read ports. Each has a 3-bit image ID and 10-bit row-major pixel index. Both read address `image_id * 1024 + row * 32 + col` using the same manifest ID. |
| `cnn_parameters_rom` | Independent enabled weight, bias, and requantization reads. The weight and bias layer codes are 0 for Conv1, 1 for Conv2 and 2 for FC. Weight address counts are 9, 72 and 288. Bias address counts are 4, 8 and 4. |
| `activation_bram` | A signed byte per address with separate read and write enables and addresses on one clock. Default depth is 2,048 bytes. The RAM starts uninitialized and has no reset. |

Each weight read returns four signed INT8 lanes in parallel. Lane 0 is bits 31:24 of the stored word and lane 3 is bits 7:0. The layer select for weights and biases is registered alongside the data so the caller can change layer on successive requests. Bias output is signed INT32. The requantization port reads the multiplier and shift together using 0 for Conv1 and 1 for Conv2. It exposes the low 17 and 6 bits of the original ROM words, whose upper bits are zero. Use the tap and channel formulas in the quantization contract.

The activation BRAM supports one read and one write on the same clock edge at distinct addresses. Same-address read/write collisions are outside the controller contract. Only read initialized locations. Use channel-major raster order and reserve addresses 0–899 for Pool1 and 900–1187 for Pool2. Conv2 can read Pool1 while writing Pool2 without changing the read schedule. A physical ping-pong pair would use at least two RAMB18 primitives for these independent buffers. The disjoint regions fit in one RAMB18 and provide the one shared activation read per tap that the four MAC lanes need. Revisit physical banking if a later schedule needs more than one distinct activation read or write per clock.

The Vivado project and synthesis scripts explicitly list the ten deployment ROMs. The project also includes the existing board self-test's two small ROMs. The Milestone 2A `expected_*.mem` CNN tensors stay out of both design filesets. The Python vector fixture is assigned only to the requantization simulation set.

## AXI4-Lite integration

`inference_axi_lite` uses a 32-bit data bus and a 12-bit byte-offset address bus by default. It holds one independent write address and data beat and allows one outstanding response per direction. The read response captures the register value at the AR handshake. Complete the B handshake before issuing a dependent read. Response data and status remain stable under backpressure. Only WSTRB bit 0 enables register side effects because all writable fields are in the lowest byte.

The [register map](quantization.md#microblaze-register-interface) gives the offsets. Unmapped, misaligned, or wrong-direction accesses return SLVERR. Busy START and IMAGE_ID writes return OKAY with no effect. An idle START on an invalid selection returns OKAY and raises sticky ERROR without issuing a start. Valid START clears DONE and ERROR and preserves the published result until the next result commit.

The interface and core share `aclk` and the same reset domain. Accept `core_start` and capture the three-bit `core_image_id` on the same rising edge. A running core pulses either `core_done` or `core_error` for one cycle and presents a defined prediction and all four signed logits for that completion edge. The wrapper captures these fields atomically, drops BUSY, sets DONE and records ERROR according to the completion pulse. The result fields have application meaning only for successful completions. Cycle count is the difference between the completion and start edge numbers, modulo 2³². Completion wins over a simultaneous status clear. The active-low reset clears pending AXI transactions, status, selection and published results. The core must discard its pending work on the same reset.

## Milestone 3A integration

Drive the read enables and addresses in advance of the MAC issue cycle. For each valid tap, combine one activation byte with the four packed weight lanes. Assert the MAC clear on the first valid tap. After the last accumulation, add the channel bias once in signed INT32. Schedule the four bias reads and requantization inputs separately from tap issue. Delay any lane, channel and spatial tags to match the requantization output, apply convolution ReLU and pool through the activation memory regions above. Keep FC outputs as signed INT32 and resolve argmax ties to the lowest class ID. Use the same core command and result ports for standalone simulation and AXI integration. Milestone 3A can use the exported golden tensors in the testbench to compare intermediate layers and logits.

## Reproduction and measured results

With the Milestone 2A Python environment active, run `python python/gen_requant_vectors.py --check` and the eight Python regressions from the README. From the repository root, run `sim_xsim.bat` with Vivado 2022.2 or `bash sim.sh` with Verilator 5 and a C++20 compiler. On Windows, use `RPS_XSIM_BUILD` to select a fresh immediate child directory when needed. Generate the Vivado project with `vivado -mode batch -source create_vivado_project.tcl`. Set `RPS_VIVADO_PROJECT_DIR` to choose an alternate project directory.

XSim matched 3,630 Python requantization vectors and flushed three in-flight samples on reset. The ROM test checked 16,384 image bytes, all four lanes at each of 369 weight addresses, 16 biases and two requantization pairs. The activation test checked all 2,048 addresses and 288 simultaneous reads and writes. The AXI mock test covered independent AW/W arrival, write strobes, stalled responses across completion, invalid accesses, three completions and active reset. The MAC test passed 50 trials across four lanes. The board self-test simulation passed in 550 cycles with zero errors and detected four injected lane errors in 550 cycles. The generated Vivado project also ran its requantization and memory simulation sets and synthesized the existing board self-test. Eight Python tests passed, including independent decoding of 20 ROMs and replay of eight images. A fresh export matched the committed files byte-for-byte.

Run `vivado -mode batch -source scripts/synth_milestone_2b.tcl` for one synthesis and timing report per top in `vivado/milestone_2b_synth/`. These are Vivado 2022.2 out-of-context estimates for `xc7s50csga324-1` at a 10 ns clock period.

| Synthesized top | LUTs | FFs | DSP48E1 | RAMB36E1 | RAMB18E1 | Estimated setup WNS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `requantize` | 220 | 147 | 2 | 0 | 0 | +5.545 ns |
| `image_roms` | 0 | 0 | 0 | 4 | 0 | N/A |
| `cnn_parameters_rom` | 81 | 62 | 0 | 0 | 2 | +8.205 ns |
| `activation_bram` | 0 | 0 | 0 | 0 | 1 | N/A |
| `inference_axi_lite` | 111 | 264 | 0 | 0 | 0 | +5.497 ns |

The ROM primitive is measured through its two wrappers. The table shows internal setup paths only and excludes top-level I/O timing and physical clock skew. The memory-only tops have no internal setup paths in this configuration. Place-and-route, integrated timing closure and board validation of the new RTL are pending.
