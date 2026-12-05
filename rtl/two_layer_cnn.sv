`timescale 1ns/1ps

module two_layer_cnn (
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic        [7:0]  image_id,
    output wire                busy,
    output wire                done,
    output wire                error,
    output wire         [31:0] cycle_count,
    input  logic               activation_read_en,
    input  logic        [10:0] activation_read_addr,
    output wire signed  [7:0]  activation_read_data
);
    // The integrated instance owns the read port while busy. Read back after done.
    conv1_pool1 #(.TWO_LAYERS(1'b1)) core (.prediction(), .logit(),
        .upload_read_en(), .upload_read_pixel(), .upload_read_data(8'sd0), .*);
endmodule
