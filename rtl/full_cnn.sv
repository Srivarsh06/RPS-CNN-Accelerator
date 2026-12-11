`timescale 1ns/1ps

module full_cnn #(
    parameter int CONV1_CHANNELS = 8,
    parameter int CONV2_CHANNELS = 16
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic        [7:0]  image_id,
    output wire                busy,
    output wire                done,
    output wire                error,
    output wire         [1:0]  prediction,
    output wire signed [31:0]  logit [0:3],
    output wire        [31:0]  cycle_count
);
    conv1_pool1 #(.FULL_NETWORK(1'b1), .CONV1_CHANNELS(CONV1_CHANNELS),
                  .CONV2_CHANNELS(CONV2_CHANNELS)) core (
        .activation_read_en(1'b0), .activation_read_addr('0), .activation_read_data(),
        .upload_read_en(), .upload_read_pixel(), .upload_read_data(8'sd0), .*
    );
endmodule
