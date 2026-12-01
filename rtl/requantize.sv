`timescale 1ns/1ps

module requantize (
    input  logic               clk,
    input  logic               rst,
    input  logic               in_valid,
    input  logic signed [31:0] accumulator,
    input  logic        [16:0] multiplier,
    input  logic        [5:0]  shift,
    input  logic               relu,
    output logic               out_valid,
    output logic signed [7:0]  result
);
    // 32 signed bits times 18 signed bits is exact in 50 signed bits.
    logic signed [49:0] product;
    logic        [49:0] magnitude;
    logic        [49:0] whole;
    logic        [5:0]  product_shift, mag_shift;
    logic               product_relu, mag_relu, shifted_relu;
    logic               mag_negative, shifted_negative, shifted_round;
    logic               product_valid, mag_valid, shifted_valid;
    logic        [7:0]  clipped;

    // For nonzero shifts, the low bit is the half-unit (round) bit.
    // Rounding the magnitude upward on that bit implements ties away from zero.
    wire [5:0] pre_shift = mag_shift == 0 ? 6'd0 : mag_shift - 6'd1;
    wire [49:0] with_round_bit = magnitude >> pre_shift;

    always_comb begin
        if (whole >= 50'd127)
            clipped = 8'd127;
        else
            clipped = whole[7:0] + {7'd0, shifted_round};
    end

    always_ff @(posedge clk) begin
        product <= accumulator * $signed({1'b0, multiplier});
        product_shift <= shift;
        product_relu <= relu;

        magnitude <= product[49] ? $unsigned(-product) : $unsigned(product);
        mag_negative <= product[49];
        mag_shift <= product_shift;
        mag_relu <= product_relu;

        shifted_round <= (mag_shift != 0) && with_round_bit[0];
        whole <= mag_shift == 0 ? with_round_bit : {1'b0, with_round_bit[49:1]};
        shifted_negative <= mag_negative;
        shifted_relu <= mag_relu;

        if (shifted_negative)
            result <= shifted_relu ? 8'sd0 : -$signed(clipped);
        else
            result <= $signed(clipped);

        if (rst) begin
            product_valid <= 1'b0;
            mag_valid <= 1'b0;
            shifted_valid <= 1'b0;
            out_valid <= 1'b0;
        end else begin
            {out_valid, shifted_valid, mag_valid, product_valid} <=
                {shifted_valid, mag_valid, product_valid, in_valid};
        end
    end
endmodule
