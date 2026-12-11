`timescale 1ns/1ps

module tb_two_layer_cnn #(
    parameter bit FULL_NETWORK = 1'b0,
    parameter int CONV1_CHANNELS = 8,
    parameter int CONV2_CHANNELS = 16
);
    localparam int GROUPS1 = CONV1_CHANNELS / 4, GROUPS2 = CONV2_CHANNELS / 4;
    localparam int CONV1 = CONV1_CHANNELS * 900, CONV2 = CONV2_CHANNELS * 169;
    localparam int POOL1 = CONV1_CHANNELS * 225, POOL2 = CONV2_CHANNELS * 36;
    localparam int CONV1_TAPS = GROUPS1 * 8100;             // MAC issues in Conv1
    localparam int TAPS2 = 9 * CONV1_CHANNELS;              // taps per Conv2 output position
    localparam int GROUP_TAPS = 169 * TAPS2;                // Conv2 issues per group of four
    localparam int CONV2_TAPS = GROUPS2 * GROUP_TAPS;
    localparam int CONV1_CYCLES = CONV1_TAPS + 13, TRANSITION = 1, CONV2_CYCLES = CONV2_TAPS + 13;
    localparam int TWO_LAYER_CYCLES = CONV1_CYCLES + TRANSITION + CONV2_CYCLES;
    localparam int FC_CYCLES = POOL2 + 9, ARGMAX_CYCLES = 1;
    localparam int TOTAL_CYCLES = TWO_LAYER_CYCLES + (FULL_NETWORK ? FC_CYCLES + ARGMAX_CYCLES : 0);
    localparam int ACT_ADDR_WIDTH = $clog2(POOL1 + POOL2);

    logic clk = 0;
    always #5 clk = ~clk;
    logic rst = 1, start = 0;
    logic [7:0] image_id = '0;
    wire busy, done, error;
    wire [31:0] cycle_count;
    logic activation_read_en = 0;
    logic [ACT_ADDR_WIDTH-1:0] activation_read_addr = '0;
    wire signed [7:0] activation_read_data;
    wire [1:0] prediction;
    wire signed [31:0] logit [0:3];
    if (FULL_NETWORK) begin : dut
        full_cnn #(.CONV1_CHANNELS(CONV1_CHANNELS), .CONV2_CHANNELS(CONV2_CHANNELS)) accelerator (.clk, .rst, .start, .image_id, .busy, .done, .error,
                              .prediction, .logit, .cycle_count);
        assign activation_read_data = '0;
    end else begin : dut
        two_layer_cnn #(.CONV1_CHANNELS(CONV1_CHANNELS), .CONV2_CHANNELS(CONV2_CHANNELS)) accelerator (.clk, .rst, .start, .image_id, .busy, .done, .error,
                                   .cycle_count, .activation_read_en, .activation_read_addr,
                                   .activation_read_data);
        assign prediction = '0;
        for (genvar lane = 0; lane < 4; lane++)
            assign logit[lane] = '0;
    end
    wire [31:0] elapsed_cycles = dut.accelerator.core.elapsed;

    logic signed [31:0] acc1 [0:8*CONV1-1], acc2 [0:8*CONV2-1];
    logic signed [31:0] bias1 [0:CONV1_CHANNELS-1], bias2 [0:CONV2_CHANNELS-1];
    logic signed [7:0] q1 [0:8*CONV1-1], q2 [0:8*CONV2-1];
    logic signed [7:0] relu1 [0:8*CONV1-1], relu2 [0:8*CONV2-1];
    logic signed [7:0] pool1 [0:8*POOL1-1], pool2 [0:8*POOL2-1];
    logic [31:0] weights2 [0:GROUPS2*TAPS2-1], weights_fc [0:POOL2-1];
    logic signed [31:0] bias_fc [0:3], expected_logit [0:31];
    logic [1:0] expected_prediction [0:7];
    int issued_fc, taps_fc, fc_snapshots, fc_bias_reads, fc_logits;
    bit [3:0] winning_classes;

    // Expose the signed pre-ReLU boundary with the same arithmetic in simulation.
    wire q_valid;
    wire signed [7:0] q_result;
    requantize before_relu (
        .clk(clk), .rst(rst), .in_valid(dut.accelerator.core.requant_in_valid),
        .accumulator(dut.accelerator.core.biased_acc), .multiplier(dut.accelerator.core.multiplier), .shift(dut.accelerator.core.shift),
        .relu(1'b0), .out_valid(q_valid), .result(q_result)
    );

    int distinct_image;
    int active_image, issued1, issued2, taps1, taps2, border_results;
    int raw_count [0:1], bias_count [0:1], result_count [0:1], writes [0:1];
    bit seen_raw [0:CONV1+CONV2-1], seen_bias [0:CONV1+CONV2-1];
    bit seen_result [0:CONV1+CONV2-1], seen_write [0:POOL1+POOL2-1];

    function automatic int conv_index(input bit layer2, input int grp, input bit border, input int tile, pos_no, lane);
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
        return ((grp * 4 + lane) * width + row) * width + col;
    endfunction

    // Independently decode each Conv2 request and check its bytes two clocks later,
    // on the same edge the MAC consumes them. Check the physical BRAM write port.
    logic [1:0] read_valid, fc_read_valid;
    logic signed [7:0] tap_data [0:1];
    logic [31:0] tap_weights [0:1];
    always @(posedge clk) begin : scoreboard
        int idx, flat_idx, golden, channel, layer, tap_no, point, row, col, addr, word_addr;
        logic signed [31:0] expected_raw;
        if ((rst || !busy) && dut.accelerator.core.activations.write_en !== 1'b0)
            $fatal(1, "BRAM write outside active inference");
        if (rst) begin
            read_valid <= '0;
            fc_read_valid <= '0;
        end else begin
            read_valid <= {read_valid[0], dut.accelerator.core.read_pool1};
            fc_read_valid <= {fc_read_valid[0], dut.accelerator.core.fc_issue};
            tap_data[1] <= tap_data[0];
            tap_weights[1] <= tap_weights[0];
            if (!busy && {dut.accelerator.core.issue, dut.accelerator.core.mac_valid, dut.accelerator.core.capture, dut.accelerator.core.serialize,
                          dut.accelerator.core.bias_valid, dut.accelerator.core.requant_in_valid, dut.accelerator.core.requant_out_valid} !== '0)
                $fatal(1, "Pipeline activity while idle");
            if (dut.accelerator.core.issue && !dut.accelerator.core.layer2)
                issued1++;
            if (dut.accelerator.core.read_pool1) begin
                if (writes[0] != POOL1 || issued2 >= CONV2_TAPS)
                    $fatal(1, "Conv2 read before Pool1 completed or excess Conv2 request");
                if (elapsed_cycles != 32'(CONV1_CYCLES + TRANSITION + issued2))
                    $fatal(1, "Unexpected Conv2 issue cycle %0d for tap %0d", elapsed_cycles, issued2);
                tap_no = issued2 % TAPS2;
                point = (issued2 / TAPS2) % 169;
                idx = conv_index(1, 0, point < 25, point < 25 ? point : (point-25)/4,
                                 point < 25 ? 0 : (point-25)%4, 0);
                row = idx / 13;
                col = idx % 13;
                channel = tap_no / 9;
                addr = channel*225 + (row + (tap_no % 9)/3)*15 + col + tap_no%3;
                word_addr = (issued2 / GROUP_TAPS)*TAPS2 + tap_no;
                if (addr >= POOL1 || dut.accelerator.core.activations.read_en !== 1'b1 ||
                    dut.accelerator.core.activations.read_addr !== ACT_ADDR_WIDTH'(addr) ||
                    dut.accelerator.core.parameters_rom.weight_en !== 1'b1 ||
                    dut.accelerator.core.parameters_rom.weight_layer !== 2'd1 ||
                    int'(dut.accelerator.core.parameters_rom.weight_addr) != word_addr ||
                    dut.accelerator.core.images.int8_en !== 1'b0)
                    $fatal(1, "Image %0d Conv2 request %0d: expected BRAM %0d ROM %0d",
                           active_image, issued2, addr, word_addr);
                tap_data[0] <= pool1[active_image*POOL1 + addr];
                tap_weights[0] <= weights2[word_addr];
                issued2++;
            end
            if (FULL_NETWORK && elapsed_cycles >= TWO_LAYER_CYCLES && busy) begin
                if (dut.accelerator.core.activations.write_en || dut.accelerator.core.requant_in_valid ||
                    dut.accelerator.core.requant_out_valid)
                    $fatal(1, "FC/argmax used the convolution output pipeline");
                if (dut.accelerator.core.fc_issue) begin
                    if (writes[1] != POOL2 || issued_fc >= POOL2 || elapsed_cycles != 32'(TWO_LAYER_CYCLES + issued_fc) ||
                        !dut.accelerator.core.activations.read_en ||
                        dut.accelerator.core.activations.read_addr !== ACT_ADDR_WIDTH'(POOL1 + issued_fc) ||
                        !dut.accelerator.core.parameters_rom.weight_en ||
                        dut.accelerator.core.parameters_rom.weight_layer !== 2'd2 ||
                        int'(dut.accelerator.core.parameters_rom.weight_addr) != issued_fc)
                        $fatal(1, "Image %0d invalid FC read at flattened tap %0d", active_image, issued_fc);
                    tap_data[0] <= pool2[active_image*POOL2 + issued_fc];
                    tap_weights[0] <= weights_fc[issued_fc];
                    issued_fc++;
                end else if (dut.accelerator.core.activations.read_en || dut.accelerator.core.parameters_rom.weight_en) begin
                    $fatal(1, "Read during FC MAC drain, bias addition or argmax");
                end
                if (dut.accelerator.core.mac.en !== fc_read_valid[1])
                    $fatal(1, "Unexpected FC MAC valid at edge %0d", elapsed_cycles + 1);
                if (fc_read_valid[1]) begin
                    if (taps_fc >= POOL2 || dut.accelerator.core.mac.a !== tap_data[1] ||
                        dut.accelerator.core.mac.clr !== (taps_fc == 0))
                        $fatal(1, "Image %0d FC activation or clear misaligned at tap %0d", active_image, taps_fc);
                    for (int lane = 0; lane < 4; lane++)
                        if (dut.accelerator.core.mac_w[lane] !== tap_weights[1][31-8*lane -: 8])
                            $fatal(1, "Image %0d FC weight misaligned at tap %0d lane %0d", active_image, taps_fc, lane);
                    taps_fc++;
                end
                if (dut.accelerator.core.parameters_rom.bias_en) begin
                    if (fc_snapshots != 1 || fc_bias_reads >= 4 ||
                        dut.accelerator.core.parameters_rom.bias_layer !== 2'd2 ||
                        int'(dut.accelerator.core.parameters_rom.bias_addr) != fc_bias_reads)
                        $fatal(1, "Unexpected FC bias read");
                    fc_bias_reads++;
                end
                if (dut.accelerator.core.bias_add_valid) begin
                    if (!dut.accelerator.core.requant_in_tag.fc || fc_logits >= 4 ||
                        dut.accelerator.core.requant_in_tag.lane !== 2'(fc_logits) ||
                        dut.accelerator.core.biased_acc !== expected_logit[active_image*4 + fc_logits])
                        $fatal(1, "Image %0d bad bias-added FC logit %0d", active_image, fc_logits);
                    fc_logits++;
                end
            end
            if (read_valid[1]) begin
                if (dut.accelerator.core.mac.en !== 1'b1 || dut.accelerator.core.mac.a !== tap_data[1] ||
                    dut.accelerator.core.mac.clr !== (taps2 % TAPS2 == 0))
                    $fatal(1, "Image %0d Conv2 activation, valid or clear misaligned at tap %0d", active_image, taps2);
                for (int lane = 0; lane < 4; lane++)
                    if (dut.accelerator.core.mac_w[lane] !== tap_weights[1][31-8*lane -: 8])
                        $fatal(1, "Image %0d Conv2 weight misaligned at tap %0d lane %0d", active_image, taps2, lane);
                taps2++;
            end else if (dut.accelerator.core.mac.en && !fc_read_valid[1]) begin
                if (taps1 >= CONV1_TAPS || dut.accelerator.core.mac.clr !== (taps1 % 9 == 0))
                    $fatal(1, "Unexpected MAC tap or clear at cycle %0d", cycle_count);
                taps1++;
            end
            if (dut.accelerator.core.capture && dut.accelerator.core.completed_tag.fc) begin
                if (!FULL_NETWORK || taps_fc != POOL2 || fc_snapshots != 0 || dut.accelerator.core.mac.en ||
                    elapsed_cycles != TWO_LAYER_CYCLES + POOL2 + 2)
                    $fatal(1, "FC accumulators captured before drain or captured repeatedly");
                for (int lane = 0; lane < 4; lane++)
                    if (dut.accelerator.core.mac_acc[lane] !== expected_logit[active_image*4 + lane] - bias_fc[lane])
                        $fatal(1, "Image %0d bad raw FC accumulator, lane %0d", active_image, lane);
                fc_snapshots++;
            end else if (dut.accelerator.core.capture) begin
                layer = int'(dut.accelerator.core.completed_tag.layer2);
                for (int lane = 0; lane < 4; lane++) begin
                    idx = conv_index(layer == 1, int'(dut.accelerator.core.completed_tag.group), dut.accelerator.core.completed_tag.border,
                                     int'(dut.accelerator.core.completed_tag.tile), int'(dut.accelerator.core.completed_tag.position), lane);
                    flat_idx = layer == 1 ? CONV1 + idx : idx;
                    channel = int'(dut.accelerator.core.completed_tag.group) * 4 + lane;
                    expected_raw = layer == 1 ? acc2[active_image*CONV2 + idx] - bias2[channel]
                                              : acc1[active_image*CONV1 + idx] - bias1[channel];
                    if (seen_raw[flat_idx] || dut.accelerator.core.mac_acc[lane] !== expected_raw)
                        $fatal(1, "Image %0d layer %0d incorrect or repeated raw MAC at index %0d: got %0d expected %0d",
                               active_image, layer+1, idx, dut.accelerator.core.mac_acc[lane], expected_raw);
                    seen_raw[flat_idx] = 1;
                    raw_count[layer]++;
                end
            end
            if (dut.accelerator.core.requant_in_valid) begin
                layer = int'(dut.accelerator.core.requant_in_tag.layer2);
                idx = conv_index(layer == 1, int'(dut.accelerator.core.requant_in_tag.group), dut.accelerator.core.requant_in_tag.border,
                                 int'(dut.accelerator.core.requant_in_tag.tile), int'(dut.accelerator.core.requant_in_tag.position),
                                 int'(dut.accelerator.core.requant_in_tag.lane));
                flat_idx = layer == 1 ? CONV1 + idx : idx;
                if (seen_bias[flat_idx] || dut.accelerator.core.biased_acc !==
                    (layer == 1 ? acc2[active_image*CONV2 + idx] : acc1[active_image*CONV1 + idx]))
                    $fatal(1, "Image %0d layer %0d incorrect or repeated biased MAC at index %0d", active_image, layer+1, idx);
                seen_bias[flat_idx] = 1;
                bias_count[layer]++;
            end
            if (q_valid !== dut.accelerator.core.requant_out_valid)
                $fatal(1, "Requantization valid mismatch");
            if (dut.accelerator.core.requant_out_valid) begin
                layer = int'(dut.accelerator.core.result_tag.layer2);
                idx = conv_index(layer == 1, int'(dut.accelerator.core.result_tag.group), dut.accelerator.core.result_tag.border,
                                 int'(dut.accelerator.core.result_tag.tile), int'(dut.accelerator.core.result_tag.position),
                                 int'(dut.accelerator.core.result_tag.lane));
                flat_idx = layer == 1 ? CONV1 + idx : idx;
                golden = active_image*(layer == 1 ? CONV2 : CONV1) + idx;
                if (seen_result[flat_idx] || q_result !== (layer == 1 ? q2[golden] : q1[golden]) ||
                    dut.accelerator.core.relu_result !== (layer == 1 ? relu2[golden] : relu1[golden]))
                    $fatal(1, "Image %0d layer %0d incorrect or repeated requant/ReLU at index %0d", active_image, layer+1, idx);
                seen_result[flat_idx] = 1;
                result_count[layer]++;
                if (dut.accelerator.core.result_tag.border) begin
                    border_results++;
                    if (dut.accelerator.core.activations.write_en !== 1'b0)
                        $fatal(1, "Discarded border generated a BRAM write");
                end
            end
            if (dut.accelerator.core.activations.write_en) begin
                addr = int'(dut.accelerator.core.activations.write_addr);
                layer = int'(dut.accelerator.core.result_tag.layer2);
                if ($isunknown(dut.accelerator.core.activations.write_addr) ||
                    (layer == 0 && (addr >= POOL1 || dut.accelerator.core.layer2)) ||
                    (layer == 1 && (addr < POOL1 || addr >= POOL1+POOL2)))
                    $fatal(1, "Layer %0d wrote outside its BRAM range: %0d", layer+1, addr);
                if (seen_write[addr] || dut.accelerator.core.activations.write_data !==
                    (layer == 1 ? pool2[active_image*POOL2 + addr-POOL1] : pool1[active_image*POOL1 + addr]))
                    $fatal(1, "Image %0d incorrect or repeated pooled byte at address %0d", active_image, addr);
                seen_write[addr] = 1;
                writes[layer]++;
                if ((addr == POOL1-1 && elapsed_cycles != CONV1_CYCLES-1) ||
                    (addr == POOL1+POOL2-1 && elapsed_cycles != TWO_LAYER_CYCLES-1))
                    $fatal(1, "Unexpected layer finish at BRAM address %0d, cycle %0d", addr, elapsed_cycles);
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
        issued_fc = 0;
        taps_fc = 0;
        fc_snapshots = 0;
        fc_bias_reads = 0;
        fc_logits = 0;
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
        if (!busy || done || error || elapsed_cycles != 0)
            $fatal(1, "Image %0d was not accepted", id);
    endtask

    task automatic read_back(input int id);
        if (FULL_NETWORK) begin
            // The standalone production top omits the debug read port. Observe
            // the actual memory after completion to check both pooled tensors.
            for (int addr = 0; addr < POOL1+POOL2; addr++)
                if (dut.accelerator.core.activations.contents[addr] !==
                    (addr < POOL1 ? pool1[id*POOL1 + addr] : pool2[id*POOL2 + addr-POOL1]))
                    $fatal(1, "Image %0d BRAM retention mismatch at %0d", id, addr);
            return;
        end
        activation_read_en = 1;
        for (int addr = 0; addr < POOL1+POOL2; addr++) begin
            activation_read_addr = ACT_ADDR_WIDTH'(addr);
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
        logic [31:0] previous_count;
        logic [1:0] previous_prediction;
        logic signed [31:0] previous_logit [0:3];
        previous_count = cycle_count;
        previous_prediction = prediction;
        previous_logit = logit;
        launch(id);
        for (int elapsed = 0; elapsed < TOTAL_CYCLES; elapsed++) begin
            if (!busy || done || error || elapsed_cycles != 32'(elapsed))
                $fatal(1, "Image %0d bad active state at cycle %0d", id, elapsed);
            if (FULL_NETWORK && (prediction !== previous_prediction || cycle_count !== previous_count ||
                                 logit[0] !== previous_logit[0] || logit[1] !== previous_logit[1] ||
                                 logit[2] !== previous_logit[2] || logit[3] !== previous_logit[3]))
                $fatal(1, "Result changed before completion at cycle %0d", elapsed);
            start = inject && (elapsed == 73 || elapsed == 9000 || elapsed == TOTAL_CYCLES-1 ||
                               (FULL_NETWORK && elapsed == TWO_LAYER_CYCLES + 12));
            if (start)
                image_id = (elapsed == 9000 || elapsed == TOTAL_CYCLES-1) ? 8'd6 : 8'hff;
            // The external port must not disturb the physical Conv2 reads.
            activation_read_en = inject;
            activation_read_addr = '1;
            @(negedge clk);
        end
        activation_read_en = 0;
        start = 0;
        if (busy || !done || error || cycle_count != TOTAL_CYCLES ||
            issued1 != CONV1_TAPS || taps1 != CONV1_TAPS || issued2 != CONV2_TAPS || taps2 != CONV2_TAPS ||
            raw_count[0] != CONV1 || bias_count[0] != CONV1 || result_count[0] != CONV1 ||
            raw_count[1] != CONV2 || bias_count[1] != CONV2 || result_count[1] != CONV2 ||
            writes[0] != POOL1 || writes[1] != POOL2 || border_results != 100 * GROUPS2 ||
            !seen_write[POOL1+POOL2-1])
            $fatal(1, "Image %0d bad completion or missing boundary samples at cycle %0d", id, cycle_count);
        if (FULL_NETWORK) begin
            if (issued_fc != POOL2 || taps_fc != POOL2 || fc_snapshots != 1 ||
                fc_bias_reads != 4 || fc_logits != 4 || prediction !== expected_prediction[id])
                $fatal(1, "Image %0d incorrect FC/argmax result or incomplete schedule", id);
            for (int lane = 0; lane < 4; lane++)
                if (logit[lane] !== expected_logit[id*4 + lane])
                    $fatal(1, "Image %0d incorrect published logit, lane %0d", id, lane);
            $display("Image %0d: class %0d, logits [%0d, %0d, %0d, %0d], %0d cycles",
                     id, prediction, logit[0], logit[1], logit[2], logit[3], cycle_count);
        end
        if (verify_bram)
            read_back(id);
        if (!FULL_NETWORK)
            $display("Image %0d passed: Conv1 %0d, transition %0d, Conv2 %0d, total %0d cycles; %0d Pool2 bytes",
                 id, CONV1_CYCLES, TRANSITION, CONV2_CYCLES, cycle_count, writes[1]);
    endtask

    task automatic reject_image(input logic [7:0] id);
        logic [31:0] previous_count;
        logic [1:0] previous_prediction;
        logic signed [31:0] previous_logit [0:3];
        previous_prediction = prediction;
        previous_logit = logit;
        previous_count = cycle_count;
        image_id = id;
        start = 1;
        @(negedge clk);
        start = 0;
        if (busy || done || !error || cycle_count !== previous_count || prediction !== previous_prediction)
            $fatal(1, "Invalid image %0d failed to return an error pulse and preserve results", id);
        for (int lane = 0; lane < 4; lane++)
            if (logit[lane] !== previous_logit[lane])
                $fatal(1, "Invalid image changed logit %0d on the error edge", lane);
        @(negedge clk);
        if (busy || done || error || cycle_count !== previous_count || prediction !== previous_prediction)
            $fatal(1, "Invalid image left residual status or changed the result");
        for (int lane = 0; lane < 4; lane++)
            if (logit[lane] !== previous_logit[lane])
                $fatal(1, "Invalid image changed logit %0d", lane);
    endtask

    task automatic abort_at(input int phase);
        launch(3);
        case (phase)
            0: begin
                repeat (6) @(negedge clk);
                if (!dut.accelerator.core.mac_valid || dut.accelerator.core.layer2)
                    $fatal(1, "Reset missed Conv1 MAC activity");
            end
            1: begin
                repeat (CONV1_CYCLES + TRANSITION + 8) @(negedge clk);
                if (!dut.accelerator.core.mac_valid || !dut.accelerator.core.layer2)
                    $fatal(1, "Reset missed Conv2 MAC activity");
            end
            2: begin
                do @(negedge clk); while (!dut.accelerator.core.requant_out_valid || !dut.accelerator.core.result_tag.layer2);
            end
            3: begin
                repeat (TWO_LAYER_CYCLES-1) @(negedge clk);
                if (!dut.accelerator.core.last_pool2_write)
                    $fatal(1, "Reset missed pending final Pool2 write");
            end
            4: begin
                repeat (TWO_LAYER_CYCLES + 8) @(negedge clk);
                if (!dut.accelerator.core.fc_issue || !dut.accelerator.core.mac_valid)
                    $fatal(1, "Reset missed FC issue");
            end
            5: begin
                repeat (TWO_LAYER_CYCLES + POOL2 + 6) @(negedge clk);
                if (!dut.accelerator.core.bias_add_valid || !dut.accelerator.core.requant_in_tag.fc)
                    $fatal(1, "Reset missed FC bias drain");
            end
            6: begin
                repeat (TOTAL_CYCLES-1) @(negedge clk);
                if (!dut.accelerator.core.publish)
                    $fatal(1, "Reset missed argmax");
            end
            7: begin
                repeat (CONV1_CYCLES-1) @(negedge clk);
                if (!dut.accelerator.core.last_pool1_write)
                    $fatal(1, "Reset missed pending final Pool1 write");
            end
            8: begin
                do @(negedge clk); while (!dut.accelerator.core.requant_out_valid || dut.accelerator.core.result_tag.layer2);
            end
            default: $fatal(1, "Unknown reset test phase");
        endcase
        if (!busy)
            $fatal(1, "Reset missed active inference");
        rst = 1;
        @(negedge clk);
        if (busy || done || error || cycle_count != 0)
            $fatal(1, "Reset did not abort cleanly in phase %0d", phase);
        if (prediction !== '0 || logit[0] !== '0 || logit[1] !== '0 || logit[2] !== '0 || logit[3] !== '0)
            $fatal(1, "Reset did not clear public results");
        rst = 0;
        repeat (12) begin
            @(negedge clk);
            if (busy || done || error || cycle_count != 0)
                $fatal(1, "Residual state after reset in phase %0d", phase);
        end
    endtask

    task automatic check_aborted_final_write(input int previous_image);
        // The last byte of the previous image must survive a reset on the write edge.
        // The reset image is ID 3; the caller picked a previous image with a different byte.
        if (FULL_NETWORK) begin
            if (dut.accelerator.core.activations.contents[POOL1+POOL2-1] !== pool2[(previous_image+1)*POOL2-1] ||
                dut.accelerator.core.activations.contents[POOL1+POOL2-1] === pool2[(3+1)*POOL2-1])
                $fatal(1, "Reset did not suppress the final BRAM write");
            return;
        end
        activation_read_en = 1;
        activation_read_addr = ACT_ADDR_WIDTH'(POOL1+POOL2-1);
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

        if (FULL_NETWORK) begin
            $readmemh("fc_biases.mem", bias_fc);
            $readmemh("fc_weights.mem", weights_fc);
            $readmemh("expected_logits.mem", expected_logit);
            $readmemh("expected_prediction.mem", expected_prediction);
        end
        repeat (2) @(negedge clk);
        rst = 0;
        reject_image(8'd8);
        for (int id = 0; id < 8; id++) begin
            run_image(id, id == 0, 1);
            // Images 0-3 are the demo cases, one correctly classified image per class.
            if (FULL_NETWORK && id < 4) begin
                if (prediction != 2'(id))
                    $fatal(1, "Demo image %0d is not classified as class %0d", id, id);
                winning_classes[prediction] = 1'b1;
            end
        end
        if (FULL_NETWORK) begin
            if (winning_classes !== 4'b1111)
                $fatal(1, "Missing a winning class");
            $display("Eight-image FC totals: 32 raw accumulators, 32 logits, 8 predictions; demo images cover all four classes");
        end
        $display("Eight-image totals (%0d/%0d channels): %0d Conv1 and %0d Conv2 samples at each of raw, biased, requantized and ReLU; %0d Pool1 and %0d Pool2 writes and readbacks",
                 CONV1_CHANNELS, CONV2_CHANNELS, 8*CONV1, 8*CONV2, 8*POOL1, 8*POOL2);

        reject_image(8'hff);
        run_image(7, 0, 0);
        run_image(0, 0, 1); // Accept the next start on the first edge after done.
        // The phase-3 reset lands on image 3's final Pool2 write. Run an image whose last
        // byte differs from image 3's first, so a leaked write would be visible.
        distinct_image = -1;
        for (int id = 0; id < 8; id++)
            if (distinct_image < 0 && pool2[(id+1)*POOL2-1] !== pool2[(3+1)*POOL2-1])
                distinct_image = id;
        if (distinct_image < 0)
            $fatal(1, "No image has a last Pool2 byte different from image 3's");
        for (int phase = 0; phase < (FULL_NETWORK ? 9 : 4); phase++) begin
            if (phase == 3)
                run_image(distinct_image, 0, 0);
            abort_at(phase);
            if (phase == 3)
                check_aborted_final_write(distinct_image);
            run_image(phase % 8, 0, 1);
        end
        if (FULL_NETWORK)
            $display("PASS: full CNN golden tensors, FC schedule, signed logits, atomic completion, BRAM preservation and reset");
        else
            $display("PASS: two-layer CNN golden tensors, BRAM preservation, repeat, reset, command rejection and pipeline alignment");
        $finish;
    end

    initial begin
        #(TOTAL_CYCLES * 10 * 40 + 1000000);
        $fatal(1, "CNN inference simulation timeout");
    end
endmodule
