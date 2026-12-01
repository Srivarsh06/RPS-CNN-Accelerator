`timescale 1ns/1ps

module tb_cnn_argmax;
    localparam logic signed [31:0] MIN = 32'sh80000000, MAX = 32'sh7fffffff;
    logic signed [31:0] score0, score1, score2, score3;
    wire [1:0] prediction;
    cnn_argmax dut (.*);

    task automatic check(input logic signed [31:0] a, b, c, d, input logic [1:0] expected);
        {score0, score1, score2, score3} = {a, b, c, d};
        #1;
        if (prediction !== expected)
            $fatal(1, "argmax(%0d,%0d,%0d,%0d) = %0d, expected %0d", a, b, c, d, prediction, expected);
    endtask

    initial begin
        // Each class wins with strictly negative inputs.
        check(-1, -2, -3, -4, 0);
        check(-4, -1, -2, -3, 1);
        check(-4, -3, -1, -2, 2);
        check(-4, -3, -2, -1, 3);
        check(MIN, MIN, MIN, MIN, 0);
        check(MIN, MAX, -1, 0, 1);
        check(MIN, MIN, MIN + 32'sd1, MIN, 2);
        check(MIN, -1, 0, MAX, 3);
        check(MAX, MAX, MAX, MAX, 0);
        check(-1, MAX, MAX, -1, 1);
        check(MIN, -1, 0, 0, 2);
        check(MAX, MIN, 0, MAX, 0);
        check(-5, -2, -2, -2, 1);
        $display("PASS: signed argmax, all winners, signed boundaries and first-index ties");
        $finish;
    end
endmodule
