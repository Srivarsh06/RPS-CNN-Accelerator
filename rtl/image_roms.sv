`timescale 1ns/1ps

module image_roms (
    input  logic               clk,
    input  logic               int8_en,
    input  logic        [2:0]  int8_image_id,
    input  logic        [9:0]  int8_pixel,
    output wire signed [7:0]   int8_data,
    input  logic               gray_en,
    input  logic        [2:0]  gray_image_id,
    input  logic        [9:0]  gray_pixel,
    output wire         [7:0]  gray_data
);
    sync_model_rom #(.ROM_STYLE("block")) quantized (
        .clk(clk), .en(int8_en), .addr({int8_image_id, int8_pixel}), .data(int8_data)
    );

    sync_model_rom #(.INIT_FILE("images_gray.mem"), .ROM_STYLE("block")) grayscale (
        .clk(clk), .en(gray_en), .addr({gray_image_id, gray_pixel}), .data(gray_data)
    );
endmodule
