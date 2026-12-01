`timescale 1ns/1ps
module tb_requantize;
    logic clk = 0;
    always #5 clk = ~clk;
    logic rst = 1, in_valid = 0;
    logic signed [31:0] accumulator;
    logic [16:0] multiplier;
    logic [5:0] shift;
    logic relu;
    wire out_valid;
    wire signed [7:0] result;
    logic [3:0] valid_history = 0;
    logic [7:0] expected, history [0:3];
    logic [63:0] vector_word;
    integer fd, scanned, sent = 0, checked = 0, aborted = 0;

    requantize dut (.*);

    always @(posedge clk) begin
        if (rst) begin
            for (int stage = 0; stage < 3; stage++)
                if (valid_history[stage])
                    aborted++;
            valid_history = 0;
        end else begin
            valid_history = {valid_history[2:0], in_valid};
            for (int stage = 3; stage > 0; stage--)
                history[stage] = history[stage-1];
            history[0] = expected;
        end
        #1;
        if (out_valid !== valid_history[3])
            $fatal(1, "Wrong valid or pipeline latency");
        if (out_valid) begin
            if (result !== history[3])
                $fatal(1, "Result %0d: got %0d, expected %0d", checked,
                       result, $signed(history[3]));
            checked++;
        end
    end

    initial begin
        fd = $fopen("requant_vectors.mem", "r");
        if (!fd)
            $fatal(1, "Missing Python vectors");
        @(negedge clk);
        rst = 0;
        in_valid = 1;
        {accumulator, multiplier, shift, relu, expected} = '0;
        repeat (3) @(negedge clk);
        rst = 1;
        in_valid = 0;
        @(negedge clk);
        rst = 0;
        scanned = $fscanf(fd, "%h", vector_word);
        while (scanned == 1) begin
            if (sent % 11 == 10) begin
                in_valid = 0;
                @(negedge clk);
            end
            {accumulator, multiplier, shift, relu, expected} = vector_word;
            in_valid = 1;
            sent++;
            @(negedge clk);
            scanned = $fscanf(fd, "%h", vector_word);
        end
        if (!$feof(fd))
            $fatal(1, "Malformed Python fixture");
        $fclose(fd);
        in_valid = 0;
        repeat (5) @(negedge clk);
        if (sent < 1000 || checked != sent || aborted != 3)
            $fatal(1, "Unexpected vector counts: sent %0d checked %0d reset %0d",
                   sent, checked, aborted);
        $display("PASS: %0d Python vectors matched and %0d in-flight inputs reset",
                 checked, aborted);
        $finish;
    end
endmodule
