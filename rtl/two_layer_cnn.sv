`timescale 1ns/1ps

module two_layer_cnn #(
    parameter int CONV1_CHANNELS = 8,
    parameter int CONV2_CHANNELS = 16,
    parameter int ACT_ADDR_WIDTH = $clog2(CONV1_CHANNELS*225 + CONV2_CHANNELS*36)
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic        [7:0]  image_id,
    output wire                busy,
    output wire                done,
    output wire                error,
    output wire         [31:0] cycle_count,
    input  logic               activation_read_en,
    input  logic [ACT_ADDR_WIDTH-1:0] activation_read_addr,
    output wire signed  [7:0]  activation_read_data
);
    // The integrated instance owns the read port while busy. Read back after done.
    conv1_pool1 #(.TWO_LAYERS(1'b1), .CONV1_CHANNELS(CONV1_CHANNELS),
                  .CONV2_CHANNELS(CONV2_CHANNELS), .ACT_ADDR_WIDTH(ACT_ADDR_WIDTH)) core (.prediction(), .logit(),
        .upload_read_en(), .upload_read_pixel(), .upload_read_data(8'sd0), .*);
endmodule
