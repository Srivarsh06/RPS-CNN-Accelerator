`timescale 1ns/1ps

module cnn_argmax (
    input  logic signed [31:0] score0, score1, score2, score3,
    output logic        [1:0]  prediction
);
    // Each comparison favors the lower class ID when scores are equal.
    wire wins01 = score0 >= score1;
    wire wins02 = score0 >= score2;
    wire wins03 = score0 >= score3;
    wire wins12 = score1 >= score2;
    wire wins13 = score1 >= score3;
    wire wins23 = score2 >= score3;

    always_comb begin
        if (wins01 && wins02 && wins03)
            prediction = 2'd0;
        else if (!wins01 && wins12 && wins13)
            prediction = 2'd1;
        else if (!wins02 && !wins12 && wins23)
            prediction = 2'd2;
        else
            prediction = 2'd3;
    end
endmodule
