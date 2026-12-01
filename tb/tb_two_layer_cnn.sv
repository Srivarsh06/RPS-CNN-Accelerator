`timescale 1ns/1ps

module tb_two_layer_cnn;
    localparam int CONV1 = 3600, CONV2 = 1352, POOL1 = 900, POOL2 = 288;
    localparam int CONV1_CYCLES = 8113, TRANSITION = 1, CONV2_CYCLES = 12181;
    localparam int TOTAL_CYCLES = CONV1_CYCLES + TRANSITION + CONV2_CYCLES;
    localparam int GROUP_TAPS = 169 * 36;

    logic clk = 0;
    always #5 clk = ~clk;
    logic rst = 1, start = 0;
    logic [7:0] image_id = '0;
    wire busy, done, error;
    wire [31:0] cycle_count;
    logic activation_read_en = 0;
    logic [10:0] activation_read_addr = '0;
    wire signed [7:0] activation_read_data;
    two_layer_cnn dut (.*);

    logic signed [31:0] acc1 [0:8*CONV1-1], acc2 [0:8*CONV2-1];
    logic signed [31:0] bias1 [0:3], bias2 [0:7];
    logic signed [7:0] q1 [0:8*CONV1-1], q2 [0:8*CONV2-1];
    logic signed [7:0] relu1 [0:8*CONV1-1], relu2 [0:8*CONV2-1];
    logic signed [7:0] pool1 [0:8*POOL1-1], pool2 [0:8*POOL2-1];
    logic [31:0] weights2 [0:71];

    // Expose the signed pre-ReLU boundary with the same arithmetic in simulation.
    wire q_valid;
    wire signed [7:0] q_result;
    requantize before_relu (
        .clk(clk), .rst(rst), .in_valid(dut.core.requant_in_valid),
        .accumulator(dut.core.biased_acc), .multiplier(dut.core.multiplier), .shift(dut.core.shift),
        .relu(1'b0), .out_valid(q_valid), .result(q_result)
    );

    int active_image, issued1, issued2, taps1, taps2, border_results;
    int raw_count [0:1], bias_count [0:1], result_count [0:1], writes [0:1];
    bit seen_raw [0:CONV1+CONV2-1], seen_bias [0:CONV1+CONV2-1];
    bit seen_result [0:CONV1+CONV2-1], seen_write [0:POOL1+POOL2-1];

    function automatic int conv_index(input bit layer2, grp, border, input int tile, pos_no, lane);
        int row, col, tiles, width;
        tiles = layer2 ? 6 : 15;
        width = layer2 ? 13 : 30;
        if (border) begin
            if (!layer2 || tile >= 25 || pos_no != 0)
                $fatal(1, "Invalid border tag: layer2=%0d tile=%0d position=%0d", layer2, tile, pos_no);
            row = tile < 12 ? tile : 12;
            col = tile < 12 ? 12 : tile - 12;
        end else begin
            if (tile >= tiles*tiles)
                $fatal(1, "Invalid pool tile %0d for layer2=%0d", tile, layer2);
            row = (tile / tiles) * 2 + pos_no / 2;
            col = (tile % tiles) * 2 + pos_no % 2;
        end
        return (((grp ? 4 : 0) + lane) * width + row) * width + col;
    endfunction

    // Independently decode each Conv2 request and check its bytes two clocks later,
    // on the same edge the MAC consumes them. Check the physical BRAM write port.
    logic [1:0] read_valid;
    logic signed [7:0] tap_data [0:1];
    logic [31:0] tap_weights [0:1];
    always @(posedge clk) begin : scoreboard
        int idx, flat_idx, golden, channel, layer, tap_no, point, row, col, addr, word_addr;
        logic signed [31:0] expected_raw;
        if ((rst || !busy) && dut.core.activations.write_en !== 1'b0)
            $fatal(1, "BRAM write outside active inference");
        if (rst) begin
            read_valid <= '0;
        end else begin
            read_valid <= {read_valid[0], dut.core.read_pool1};
            tap_data[1] <= tap_data[0];
            tap_weights[1] <= tap_weights[0];
            if (!busy && {dut.core.issue, dut.core.mac_valid, dut.core.capture, dut.core.serialize,
                          dut.core.bias_valid, dut.core.requant_in_valid, dut.core.requant_out_valid} !== '0)
                $fatal(1, "Pipeline activity while idle");
            if (dut.core.issue && !dut.core.layer2)
                issued1++;
            if (dut.core.read_pool1) begin
                if (writes[0] != POOL1 || issued2 >= GROUP_TAPS*2)
                    $fatal(1, "Conv2 read before Pool1 completed or excess Conv2 request");
                if (cycle_count != 32'(CONV1_CYCLES + TRANSITION + issued2))
                    $fatal(1, "Unexpected Conv2 issue cycle %0d for tap %0d", cycle_count, issued2);
                tap_no = issued2 % 36;
                point = (issued2 / 36) % 169;
                idx = conv_index(1, 0, point < 25, point < 25 ? point : (point-25)/4,
                                 point < 25 ? 0 : (point-25)%4, 0);
                row = idx / 13;
                col = idx % 13;
                channel = tap_no / 9;
                addr = channel*225 + (row + (tap_no % 9)/3)*15 + col + tap_no%3;
                word_addr = (issued2 / GROUP_TAPS)*36 + tap_no;
                if (addr >= POOL1 || dut.core.activations.read_en !== 1'b1 ||
                    dut.core.activations.read_addr !== 11'(addr) ||
                    dut.core.parameters_rom.weight_en !== 1'b1 ||
                    dut.core.parameters_rom.weight_layer !== 2'd1 ||
                    dut.core.parameters_rom.weight_addr !== 9'(word_addr) ||
                    dut.core.images.int8_en !== 1'b0)
                    $fatal(1, "Image %0d Conv2 request %0d: expected BRAM %0d ROM %0d",
                           active_image, issued2, addr, word_addr);
                tap_data[0] <= pool1[active_image*POOL1 + addr];
                tap_weights[0] <= weights2[word_addr];
                issued2++;
            end
            if (read_valid[1]) begin
                if (dut.core.mac.en !== 1'b1 || dut.core.mac.a !== tap_data[1] ||
                    dut.core.mac.clr !== (taps2 % 36 == 0))
                    $fatal(1, "Image %0d Conv2 activation, valid or clear misaligned at tap %0d", active_image, taps2);
                for (int lane = 0; lane < 4; lane++)
                    if (dut.core.mac_w[lane] !== tap_weights[1][31-8*lane -: 8])
                        $fatal(1, "Image %0d Conv2 weight misaligned at tap %0d lane %0d", active_image, taps2, lane);
                taps2++;
            end else if (dut.core.mac.en) begin
                if (taps1 >= 8100 || dut.core.mac.clr !== (taps1 % 9 == 0))
                    $fatal(1, "Unexpected MAC tap or clear at cycle %0d", cycle_count);
                taps1++;
            end
            if (dut.core.capture) begin
                layer = int'(dut.core.completed_tag.layer2);
                for (int lane = 0; lane < 4; lane++) begin
                    idx = conv_index(layer == 1, dut.core.completed_tag.group, dut.core.completed_tag.border,
                                     int'(dut.core.completed_tag.tile), int'(dut.core.completed_tag.position), lane);
                    flat_idx = layer == 1 ? CONV1 + idx : idx;
                    channel = int'({dut.core.completed_tag.group, 2'(lane)});
                    expected_raw = layer == 1 ? acc2[active_image*CONV2 + idx] - bias2[channel]
                                              : acc1[active_image*CONV1 + idx] - bias1[channel];
                    if (seen_raw[flat_idx] || dut.core.mac_acc[lane] !== expected_raw)
                        $fatal(1, "Image %0d layer %0d incorrect or repeated raw MAC at index %0d: got %0d expected %0d",
                               active_image, layer+1, idx, dut.core.mac_acc[lane], expected_raw);
                    seen_raw[flat_idx] = 1;
                    raw_count[layer]++;
                end
            end
            if (dut.core.requant_in_valid) begin
                layer = int'(dut.core.requant_in_tag.layer2);
                idx = conv_index(layer == 1, dut.core.requant_in_tag.group, dut.core.requant_in_tag.border,
                                 int'(dut.core.requant_in_tag.tile), int'(dut.core.requant_in_tag.position),
                                 int'(dut.core.requant_in_tag.lane));
                flat_idx = layer == 1 ? CONV1 + idx : idx;
                if (seen_bias[flat_idx] || dut.core.biased_acc !==
                    (layer == 1 ? acc2[active_image*CONV2 + idx] : acc1[active_image*CONV1 + idx]))
                    $fatal(1, "Image %0d layer %0d incorrect or repeated biased MAC at index %0d", active_image, layer+1, idx);
                seen_bias[flat_idx] = 1;
                bias_count[layer]++;
            end
            if (q_valid !== dut.core.requant_out_valid)
                $fatal(1, "Requantization valid mismatch");
            if (dut.core.requant_out_valid) begin
                layer = int'(dut.core.result_tag.layer2);
                idx = conv_index(layer == 1, dut.core.result_tag.group, dut.core.result_tag.border,
                                 int'(dut.core.result_tag.tile), int'(dut.core.result_tag.position),
                                 int'(dut.core.result_tag.lane));
                flat_idx = layer == 1 ? CONV1 + idx : idx;
                golden = active_image*(layer == 1 ? CONV2 : CONV1) + idx;
                if (seen_result[flat_idx] || q_result !== (layer == 1 ? q2[golden] : q1[golden]) ||
                    dut.core.relu_result !== (layer == 1 ? relu2[golden] : relu1[golden]))
                    $fatal(1, "Image %0d layer %0d incorrect or repeated requant/ReLU at index %0d", active_image, layer+1, idx);
                seen_result[flat_idx] = 1;
                result_count[layer]++;
                if (dut.core.result_tag.border) begin
                    border_results++;
                    if (dut.core.activations.write_en !== 1'b0)
                        $fatal(1, "Discarded border generated a BRAM write");
                end
            end
            if (dut.core.activations.write_en) begin
                addr = int'(dut.core.activations.write_addr);
                layer = int'(dut.core.result_tag.layer2);
                if ($isunknown(dut.core.activations.write_addr) ||
                    (layer == 0 && (addr >= POOL1 || dut.core.layer2)) ||
                    (layer == 1 && (addr < POOL1 || addr >= POOL1+POOL2)))
                    $fatal(1, "Layer %0d wrote outside its BRAM range: %0d", layer+1, addr);
                if (seen_write[addr] || dut.core.activations.write_data !==
                    (layer == 1 ? pool2[active_image*POOL2 + addr-POOL1] : pool1[active_image*POOL1 + addr]))
                    $fatal(1, "Image %0d incorrect or repeated pooled byte at address %0d", active_image, addr);
                seen_write[addr] = 1;
                writes[layer]++;
                if ((addr == POOL1-1 && cycle_count != CONV1_CYCLES-1) ||
                    (addr == POOL1+POOL2-1 && cycle_count != TOTAL_CYCLES-1))
                    $fatal(1, "Unexpected layer finish at BRAM address %0d, cycle %0d", addr, cycle_count);
            end
        end
    end

    task automatic launch(input int id);
        if (busy)
            $fatal(1, "Test attempted to launch while busy");
        active_image = id;
        issued1 = 0;
        issued2 = 0;
        taps1 = 0;
        taps2 = 0;
        border_results = 0;
        foreach (raw_count[i]) begin
            raw_count[i] = 0;
            bias_count[i] = 0;
            result_count[i] = 0;
            writes[i] = 0;
        end
        foreach (seen_raw[i]) begin
            seen_raw[i] = 0;
            seen_bias[i] = 0;
            seen_result[i] = 0;
        end
        foreach (seen_write[i])
            seen_write[i] = 0;
        image_id = 8'(id);
        start = 1;
        @(negedge clk);
        start = 0;
        if (!busy || done || error || cycle_count != 0)
            $fatal(1, "Image %0d was not accepted", id);
    endtask

    task automatic read_back(input int id);
        activation_read_en = 1;
        for (int addr = 0; addr < POOL1+POOL2; addr++) begin
            activation_read_addr = 11'(addr);
            @(negedge clk);
            if (activation_read_data !== (addr < POOL1 ? pool1[id*POOL1 + addr]
                                                       : pool2[id*POOL2 + addr-POOL1]))
                $fatal(1, "Image %0d BRAM readback mismatch at %0d", id, addr);
            if (busy || done || error || cycle_count != TOTAL_CYCLES)
                $fatal(1, "Unexpected control status during readback");
        end
        activation_read_en = 0;
    endtask

    task automatic run_image(input int id, input bit inject, verify_bram);
        launch(id);
        for (int elapsed = 0; elapsed < TOTAL_CYCLES; elapsed++) begin
            if (!busy || done || error || cycle_count != 32'(elapsed))
                $fatal(1, "Image %0d bad active state at cycle %0d", id, elapsed);
            start = inject && (elapsed == 73 || elapsed == 9000 || elapsed == TOTAL_CYCLES-1);
            if (start)
                image_id = elapsed == 9000 ? 8'd6 : 8'hff;
            // The external port must not disturb the physical Conv2 reads.
            activation_read_en = inject;
            activation_read_addr = 11'd2047;
            @(negedge clk);
        end
        activation_read_en = 0;
        start = 0;
        if (busy || !done || error || cycle_count != TOTAL_CYCLES ||
            issued1 != 8100 || taps1 != 8100 || issued2 != 12168 || taps2 != 12168 ||
            raw_count[0] != CONV1 || bias_count[0] != CONV1 || result_count[0] != CONV1 ||
            raw_count[1] != CONV2 || bias_count[1] != CONV2 || result_count[1] != CONV2 ||
            writes[0] != POOL1 || writes[1] != POOL2 || border_results != 200 ||
            !seen_write[POOL1+POOL2-1])
            $fatal(1, "Image %0d bad completion or missing boundary samples at cycle %0d", id, cycle_count);
        if (verify_bram)
            read_back(id);
        $display("Image %0d passed: Conv1 %0d, transition %0d, Conv2 %0d, total %0d cycles; %0d Pool2 bytes",
                 id, CONV1_CYCLES, TRANSITION, CONV2_CYCLES, cycle_count, writes[1]);
    endtask

    task automatic reject_image(input logic [7:0] id);
        logic [31:0] previous_count;
        previous_count = cycle_count;
        image_id = id;
        start = 1;
        @(negedge clk);
        start = 0;
        if (busy || done || !error || cycle_count != previous_count)
            $fatal(1, "Invalid image %0d failed to return an error pulse", id);
        @(negedge clk);
        if (busy || done || error)
            $fatal(1, "Invalid image left residual status");
    endtask

    task automatic abort_at(input int phase);
        launch(3);
        case (phase)
            0: begin
                repeat (6) @(negedge clk);
                if (!dut.core.mac_valid || dut.core.layer2)
                    $fatal(1, "Reset missed Conv1 MAC activity");
            end
            1: begin
                repeat (CONV1_CYCLES + TRANSITION + 8) @(negedge clk);
                if (!dut.core.mac_valid || !dut.core.layer2)
                    $fatal(1, "Reset missed Conv2 MAC activity");
            end
            2: begin
                do @(negedge clk); while (!dut.core.requant_out_valid || !dut.core.result_tag.layer2);
            end
            3: begin
                repeat (TOTAL_CYCLES-1) @(negedge clk);
                if (!dut.core.last_pool2_write)
                    $fatal(1, "Reset missed pending final Pool2 write");
            end
            default: $fatal(1, "Unknown reset test phase");
        endcase
        if (!busy)
            $fatal(1, "Reset missed active inference");
        rst = 1;
        @(negedge clk);
        if (busy || done || error || cycle_count != 0)
            $fatal(1, "Reset did not abort cleanly in phase %0d", phase);
        rst = 0;
        repeat (12) begin
            @(negedge clk);
            if (busy || done || error || cycle_count != 0)
                $fatal(1, "Residual state after reset in phase %0d", phase);
        end
    endtask

    task automatic check_aborted_final_write(input int previous_image);
        // The last byte of the previous image must survive a reset on the write edge.
        // The reset image is ID 3 and has a different golden byte at this address.
        activation_read_en = 1;
        activation_read_addr = 11'(POOL1+POOL2-1);
        @(negedge clk);
        activation_read_en = 0;
        if (activation_read_data !== pool2[(previous_image+1)*POOL2-1] ||
            activation_read_data === pool2[(3+1)*POOL2-1])
            $fatal(1, "Reset did not suppress the final BRAM write");
    endtask

    initial begin
        $readmemh("conv1_biases.mem", bias1);
        $readmemh("conv2_biases.mem", bias2);
        $readmemh("conv2_weights.mem", weights2);
        $readmemh("expected_conv1_acc.mem", acc1);
        $readmemh("expected_conv2_acc.mem", acc2);
        $readmemh("expected_conv1_q.mem", q1);
        $readmemh("expected_conv2_q.mem", q2);
        $readmemh("expected_conv1_relu.mem", relu1);
        $readmemh("expected_conv2_relu.mem", relu2);
        $readmemh("expected_conv1_pool.mem", pool1);
        $readmemh("expected_conv2_pool.mem", pool2);

        repeat (2) @(negedge clk);
        rst = 0;
        reject_image(8'd8);
        for (int id = 0; id < 8; id++)
            run_image(id, id == 0, 1);
        $display("Eight-image totals: 28800 Conv1 and 10816 Conv2 samples at each of raw, biased, requantized and ReLU; 7200 Pool1 and 2304 Pool2 writes and readbacks");

        reject_image(8'hff);
        run_image(7, 0, 0);
        run_image(0, 0, 1); // Accept the next start on the first edge after done.
        for (int phase = 0; phase < 4; phase++) begin
            abort_at(phase);
            if (phase == 3)
                check_aborted_final_write(phase - 1);
            run_image(phase, 0, 1);
        end
        $display("PASS: two-layer CNN golden tensors, BRAM preservation, repeat, reset, command rejection and pipeline alignment");
        $finish;
    end

    initial begin
        #4500000;
        $fatal(1, "Two-layer inference simulation timeout");
    end
endmodule
