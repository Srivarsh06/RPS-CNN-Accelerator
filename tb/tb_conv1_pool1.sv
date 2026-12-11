`timescale 1ns/1ps

module tb_conv1_pool1 #(parameter int CONV1_CHANNELS = 8, parameter int CONV2_CHANNELS = 16);
    localparam int IMAGE_COUNT = 8;
    localparam int GROUPS = CONV1_CHANNELS / 4;
    localparam int CONV_SIZE = CONV1_CHANNELS * 900;
    localparam int POOL_SIZE = CONV1_CHANNELS * 225;
    localparam int MAC_CYCLES = GROUPS * 8100;      // 900 positions x 9 taps per group of four
    localparam int INFERENCE_CYCLES = MAC_CYCLES + 13;
    localparam int ACT_ADDR_WIDTH = $clog2(CONV1_CHANNELS*225 + CONV2_CHANNELS*36);

    logic clk = 0;
    always #5 clk = ~clk;
    logic rst = 1, start = 0;
    logic [7:0] image_id = '0;
    wire busy, done, error;
    wire [31:0] cycle_count;
    logic activation_read_en = 0;
    logic [ACT_ADDR_WIDTH-1:0] activation_read_addr = '0;
    wire signed [7:0] activation_read_data;

    logic signed [31:0] expected_acc [0:IMAGE_COUNT*CONV_SIZE-1];
    logic signed [31:0] expected_bias [0:CONV1_CHANNELS-1];
    logic signed [7:0] expected_q [0:IMAGE_COUNT*CONV_SIZE-1];
    logic signed [7:0] expected_relu [0:IMAGE_COUNT*CONV_SIZE-1];
    logic signed [7:0] expected_pool [0:IMAGE_COUNT*POOL_SIZE-1];

    int active_image, issued, mac_taps, raw_count, bias_count, relu_count, write_count;
    bit seen_raw [0:CONV_SIZE-1];
    bit seen_bias [0:CONV_SIZE-1];
    bit seen_relu [0:CONV_SIZE-1];
    bit seen_write [0:POOL_SIZE-1];

    conv1_pool1 #(.CONV1_CHANNELS(CONV1_CHANNELS), .CONV2_CHANNELS(CONV2_CHANNELS)) dut (.prediction(), .logit(),
        .upload_read_en(), .upload_read_pixel(), .upload_read_data(8'sd0), .*);

    // The deployment pipeline folds saturation and ReLU into one stage.
    // Observe pre-ReLU values with a simulation-only ReLU-disabled copy.
    wire q_valid;
    wire signed [7:0] q_result;
    requantize before_relu (
        .clk(clk), .rst(rst), .in_valid(dut.requant_in_valid),
        .accumulator(dut.biased_acc), .multiplier(dut.multiplier), .shift(dut.shift),
        .relu(1'b0), .out_valid(q_valid), .result(q_result)
    );

    function automatic int conv_index(input int tile, position, channel);
        int row, col;
        row = (tile / 15) * 2 + (position / 2);
        col = (tile % 15) * 2 + (position % 2);
        return (channel * 30 + row) * 30 + col;
    endfunction

    // Observe inputs on their consuming edges, including the physical RAM port.
    always @(posedge clk) begin : scoreboard
        int idx, golden, tap_no, pos_no, tile, pixel, grp, channel;
        if ((rst || !busy) && dut.activations.write_en !== 1'b0)
            $fatal(1, "Activation write without an active transaction");
        if (!rst) begin
            if (!busy && {dut.issue, dut.mac_valid, dut.capture, dut.serialize,
                          dut.bias_valid, dut.requant_in_valid, dut.requant_out_valid} !== '0)
                $fatal(1, "Pipeline activity after idle or completion");
            if (dut.issue) begin
                tap_no = issued % 9;
                pos_no = (issued / 9) % 4;
                tile = (issued / 36) % 225;
                grp = issued / 8100;
                pixel = ((tile / 15) * 2 + pos_no / 2 + tap_no / 3) * 32
                        + (tile % 15) * 2 + pos_no % 2 + tap_no % 3;
                if (issued >= MAC_CYCLES || dut.images.int8_image_id !== 3'(active_image) ||
                    dut.images.int8_pixel !== 10'(pixel) ||
                    int'(dut.parameters_rom.weight_addr) != grp*9 + tap_no || dut.group !== grp)
                    $fatal(1, "Image %0d invalid ROM request %0d", active_image, issued);
                issued++;
            end
            if (dut.mac.en) begin
                if (mac_taps >= MAC_CYCLES || dut.mac.clr !== (mac_taps % 9 == 0))
                    $fatal(1, "Image %0d invalid MAC tap or clear %0d", active_image, mac_taps);
                mac_taps++;
            end
            if (dut.capture) begin
                for (int lane = 0; lane < 4; lane++) begin
                    channel = int'(dut.completed_tag.group) * 4 + lane;
                    idx = conv_index(int'(dut.completed_tile), int'(dut.completed_position), channel);
                    golden = active_image*CONV_SIZE + idx;
                    if (idx < 0 || idx >= CONV_SIZE || seen_raw[idx])
                        $fatal(1, "Invalid or duplicate MAC sample %0d", idx);
                    // Exported accumulators include bias. Subtract the independently
                    // loaded exported bias to recover the expected raw dot product.
                    if (dut.mac_acc[lane] !== expected_acc[golden] - expected_bias[channel])
                        $fatal(1, "Image %0d raw MAC mismatch at index %0d: got %0d expected %0d",
                               active_image, idx, dut.mac_acc[lane],
                               expected_acc[golden] - expected_bias[channel]);
                    seen_raw[idx] = 1;
                    raw_count++;
                end
            end
            if (dut.requant_in_valid) begin
                idx = conv_index(int'(dut.requant_in_tag.tile), int'(dut.requant_in_tag.position),
                                 int'(dut.requant_in_tag.group) * 4 + int'(dut.requant_in_tag.lane));
                if (idx < 0 || idx >= CONV_SIZE || seen_bias[idx])
                    $fatal(1, "Invalid or duplicate biased sample %0d", idx);
                if (dut.biased_acc !== expected_acc[active_image*CONV_SIZE + idx])
                    $fatal(1, "Image %0d biased accumulator mismatch at index %0d", active_image, idx);
                seen_bias[idx] = 1;
                bias_count++;
            end
            if (q_valid !== dut.requant_out_valid)
                $fatal(1, "Requantization output valid mismatch");
            if (dut.requant_out_valid) begin
                idx = conv_index(int'(dut.result_tag.tile), int'(dut.result_tag.position),
                                 int'(dut.result_tag.group) * 4 + int'(dut.result_tag.lane));
                golden = active_image*CONV_SIZE + idx;
                if (idx < 0 || idx >= CONV_SIZE || seen_relu[idx])
                    $fatal(1, "Invalid or duplicate ReLU sample %0d", idx);
                if (q_result !== expected_q[golden] || dut.relu_result !== expected_relu[golden])
                    $fatal(1, "Image %0d requantization/ReLU mismatch at index %0d", active_image, idx);
                seen_relu[idx] = 1;
                relu_count++;
            end
            if (dut.activations.write_en) begin
                idx = int'(dut.activations.write_addr);
                if ($isunknown(dut.activations.write_addr) || idx >= POOL_SIZE)
                    $fatal(1, "Out-of-range activation write at %0d", idx);
                if (seen_write[idx])
                    $fatal(1, "Duplicate activation write at %0d", idx);
                if (dut.activations.write_data !== expected_pool[active_image*POOL_SIZE + idx])
                    $fatal(1, "Image %0d pooled write mismatch at address %0d", active_image, idx);
                seen_write[idx] = 1;
                write_count++;
            end
        end
    end

    task automatic begin_inference(input int id);
        if (busy)
            $fatal(1, "Test tried to begin a transaction while busy");
        active_image = id;
        issued = 0;
        mac_taps = 0;
        raw_count = 0;
        bias_count = 0;
        relu_count = 0;
        write_count = 0;
        foreach (seen_raw[i]) begin
            seen_raw[i] = 0;
            seen_bias[i] = 0;
            seen_relu[i] = 0;
        end
        foreach (seen_write[i])
            seen_write[i] = 0;
        image_id = 8'(id);
        start = 1;
        @(negedge clk);
        start = 0;
        if (!busy || done || error || cycle_count != 0)
            $fatal(1, "Image %0d was not accepted cleanly", id);
    endtask

    task automatic run_inference(input int id, input bit inject_starts, input bit read_back = 1);
        int elapsed;
        begin_inference(id);
        elapsed = 0;
        while (!done) begin
            if (!busy || error || cycle_count != 32'(elapsed))
                $fatal(1, "Image %0d unexpected busy, error or cycle count", id);
            // Change ID and request a new inference in ISSUE and on the final
            // DRAIN cycle. Neither request may affect the active inference.
            start = inject_starts && (elapsed == 73 || elapsed == INFERENCE_CYCLES-1);
            if (start)
                image_id = elapsed == 73 ? 8'd6 : 8'hff;
            @(negedge clk);
            elapsed++;
        end
        start = 0;
        if (busy || error || elapsed != INFERENCE_CYCLES || cycle_count != 32'(elapsed) ||
            issued != MAC_CYCLES || mac_taps != MAC_CYCLES ||
            raw_count != CONV_SIZE || bias_count != CONV_SIZE ||
            relu_count != CONV_SIZE || write_count != POOL_SIZE)
            $fatal(1, "Image %0d premature or incorrect completion at cycle %0d", id, elapsed);

        if (read_back) begin
            activation_read_en = 1;
            for (int addr = 0; addr < POOL_SIZE; addr++) begin
                activation_read_addr = ACT_ADDR_WIDTH'(addr);
                @(negedge clk);
                if (activation_read_data !== expected_pool[id*POOL_SIZE + addr])
                    $fatal(1, "Image %0d BRAM readback mismatch at address %0d", id, addr);
                if (busy || done || error || cycle_count != INFERENCE_CYCLES)
                    $fatal(1, "Status changed during idle readback");
            end
            activation_read_en = 0;
        end
        $display("Image %0d passed in %0d cycles (%0d samples per boundary, %0d BRAM writes)",
                 id, elapsed, CONV_SIZE, POOL_SIZE);
    endtask

    task automatic reject_image(input logic [7:0] invalid_id);
        logic [31:0] previous_count;
        previous_count = cycle_count;
        image_id = invalid_id;
        start = 1;
        @(negedge clk);
        start = 0;
        if (busy || done || !error || cycle_count != previous_count)
            $fatal(1, "Invalid image ID %0d did not return an error pulse", invalid_id);
        @(negedge clk);
        if (busy || done || error)
            $fatal(1, "Invalid start left residual status");
    endtask

    task automatic abort_inference(input int at_cycle);
        begin_inference(3);
        repeat (at_cycle) @(negedge clk);
        if (!busy || !dut.requant_out_valid || cycle_count != 32'(at_cycle))
            $fatal(1, "Reset test missed an active requantization result");
        rst = 1;
        @(negedge clk);
        if (busy || done || error || cycle_count != 0)
            $fatal(1, "Reset did not abort the transaction cleanly");
        rst = 0;
        repeat (12) begin
            @(negedge clk);
            if (busy || done || error)
                $fatal(1, "Aborted transaction produced residual status");
        end
    endtask

    initial begin
        $readmemh("conv1_biases.mem", expected_bias);
        $readmemh("expected_conv1_acc.mem", expected_acc);
        $readmemh("expected_conv1_q.mem", expected_q);
        $readmemh("expected_conv1_relu.mem", expected_relu);
        $readmemh("expected_conv1_pool.mem", expected_pool);

        repeat (2) @(negedge clk);
        rst = 0;
        reject_image(8'd8);
        for (int id = 0; id < IMAGE_COUNT; id++)
            run_inference(id, id == 0);
        $display("Eight-image total: %0d raw, biased, requantized and ReLU values each; %0d pooled bytes (%0d/%0d channels)",
                 IMAGE_COUNT*CONV_SIZE, IMAGE_COUNT*POOL_SIZE, CONV1_CHANNELS, CONV2_CHANNELS);

        reject_image(8'hff);
        run_inference(7, 0, 0);
        run_inference(7, 0); // Restart on the first edge after done.
        abort_inference(18); // MAC issue and requantization still active.
        run_inference(0, 0);
        abort_inference(INFERENCE_CYCLES-1); // Suppress the pending final write.
        run_inference(6, 0);

        $display("PASS: Conv1/Pool1 integer references, repeat, reset, busy/invalid starts and pipeline drain");
        $finish;
    end

    initial begin
        #(INFERENCE_CYCLES * 10 * 20 + 100000);
        $fatal(1, "Conv1/Pool1 simulation timeout");
    end
endmodule
