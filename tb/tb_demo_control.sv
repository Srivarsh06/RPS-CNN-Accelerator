`timescale 1ns/1ps
// demo_control driving the real full_cnn: auto-run after reset, one run per switch
// setting (all eight images against expected_prediction.mem), a button re-run, and a
// switch change mid-inference settling on the final selection.
module tb_demo_control #(parameter int CONV1_CHANNELS = 8, parameter int CONV2_CHANNELS = 16);
    // Conv1 + switch + Conv2 + FC + argmax, as in tb_two_layer_cnn
    localparam int CNN_CYCLES = (CONV1_CHANNELS / 4) * 8100 + 13 + 1
                              + (CONV2_CHANNELS / 4) * 169 * 9 * CONV1_CHANNELS + 13
                              + CONV2_CHANNELS * 36 + 9 + 1;
    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    logic [2:0]  sw = 3'd0;
    logic        run_btn = 1'b0;
    logic        start, busy, done, error;
    logic [7:0]  image_id;
    logic [1:0]  core_prediction, prediction;
    logic signed [31:0] logit [0:3];
    logic [31:0] core_cycle_count, cycle_count;
    logic        result_valid;
    logic [2:0]  result_id;
    logic [15:0] run_count;

    full_cnn #(.CONV1_CHANNELS(CONV1_CHANNELS), .CONV2_CHANNELS(CONV2_CHANNELS)) cnn (.clk, .rst, .start, .image_id, .busy, .done, .error,
                  .prediction(core_prediction), .logit, .cycle_count(core_cycle_count));
    demo_control dut (.clk, .rst, .sw, .run_btn, .start, .image_id, .busy, .done, .error,
                      .core_prediction, .core_cycle_count,
                      .result_valid, .result_id, .prediction, .cycle_count, .run_count);

    logic [7:0] expected [0:7];
    initial $readmemh("expected_prediction.mem", expected);

    int errors = 0;
    always @(posedge clk) if (!rst && start && busy) begin
        errors++;
        $display("start issued while busy at %0t", $time);
    end

    task automatic wait_runs(input int n);
        fork
            wait (run_count == n);
            begin repeat (3 * CNN_CYCLES) @(posedge clk); $fatal(1, "TIMEOUT waiting for run %0d", n); end
        join_any
        disable fork;
        @(negedge clk);
    endtask

    task automatic check(input int id, input int runs, input string what);
        if (!result_valid || result_id != id || prediction != expected[id][1:0] ||
            cycle_count != CNN_CYCLES || run_count != runs) begin
            errors++;
            $display("FAIL %s: valid %0b id %0d pred %0d (exp %0d) cycles %0d runs %0d (exp %0d)",
                     what, result_valid, result_id, prediction, expected[id], cycle_count, run_count, runs);
        end else
            $display("%-22s image %0d -> class %0d in %0d cycles", what, id, prediction, cycle_count);
    endtask

    initial begin
        repeat (5) @(posedge clk); #1 rst = 0;

        wait_runs(1);
        check(0, 1, "auto-run after reset");

        for (int id = 1; id < 8; id++) begin
            sw = 3'(id);
            wait_runs(id + 1);
            check(id, id + 1, "switch change");
        end

        run_btn = 1'b1; repeat (10) @(posedge clk); #1 run_btn = 1'b0;
        wait_runs(9);
        check(7, 9, "button re-run");

        // Change the switches while image 2 is running: it finishes, then 3 runs.
        sw = 3'd2;
        wait (busy); repeat (100) @(posedge clk); #1 sw = 3'd3;
        wait_runs(11);
        check(3, 11, "change while busy");
        repeat (100) @(posedge clk);
        if (busy || run_count != 11) begin errors++; $display("FAIL: extra run after settling"); end

        if (errors == 0) $display("PASS: demo_control ran all 8 images, the re-run, and the mid-run change correctly");
        else             $fatal(1, "FAIL: %0d demo_control errors", errors);
        $finish;
    end
endmodule
