`timescale 1ns/1ps
// AXI4-Lite CNN peripheral for the MicroBlaze system: the register map of
// inference_axi_lite plus an uploaded image (ID 8). Software writes the image's INT8
// pixels (0x400-0x7FF, read by the CNN) and grayscale pixels (0x800-0xBFF, read by the
// HDMI display on the pixel clock), then selects ID 8 and starts as for a stored image.
module cnn_upload_system #(
    parameter int CONV1_CHANNELS = 8,
    parameter int CONV2_CHANNELS = 16
) (
    input  logic         aclk,
    input  logic         aresetn,
    input  logic [11:0]  s_axi_awaddr,
    input  logic [2:0]   s_axi_awprot,
    input  logic         s_axi_awvalid,
    output wire          s_axi_awready,
    input  logic [31:0]  s_axi_wdata,
    input  logic [3:0]   s_axi_wstrb,
    input  logic         s_axi_wvalid,
    output wire          s_axi_wready,
    output wire  [1:0]   s_axi_bresp,
    output wire          s_axi_bvalid,
    input  logic         s_axi_bready,
    input  logic [11:0]  s_axi_araddr,
    input  logic [2:0]   s_axi_arprot,
    input  logic         s_axi_arvalid,
    output wire          s_axi_arready,
    output wire  [31:0]  s_axi_rdata,
    output wire  [1:0]   s_axi_rresp,
    output wire          s_axi_rvalid,
    input  logic         s_axi_rready,

    // Latest completed inference, for the board displays (aclk domain)
    output wire          busy,
    output logic         result_valid,
    output logic [3:0]   result_id,       // 0-7 stored image, 8 uploaded
    output logic [1:0]   prediction,
    output logic [31:0]  cycle_count,

    // Uploaded grayscale image for the display: data one pix_clk cycle after the address
    input  logic         pix_clk,
    input  logic [9:0]   pix_addr,        // row * 32 + col
    output logic [7:0]   pix_gray
);
    logic               core_start, core_done, core_error, core_upload;
    logic        [2:0]  core_image_id;
    logic        [1:0]  core_prediction;
    logic signed [31:0] core_logit [0:3];
    logic        [31:0] core_cycles;
    logic               upload_int8_we, upload_gray_we;
    logic        [7:0]  upload_word;
    logic        [31:0] upload_data;
    logic        [3:0]  upload_strb;

    inference_axi_lite #(.ADDR_WIDTH(12), .UPLOAD_IMAGE(1'b1)) regs (
        .aclk, .aresetn,
        .s_axi_awaddr, .s_axi_awprot, .s_axi_awvalid, .s_axi_awready,
        .s_axi_wdata, .s_axi_wstrb, .s_axi_wvalid, .s_axi_wready,
        .s_axi_bresp, .s_axi_bvalid, .s_axi_bready,
        .s_axi_araddr, .s_axi_arprot, .s_axi_arvalid, .s_axi_arready,
        .s_axi_rdata, .s_axi_rresp, .s_axi_rvalid, .s_axi_rready,
        .core_start, .core_image_id, .core_done, .core_error,
        .core_prediction, .core_logit,
        .core_upload, .upload_int8_we, .upload_gray_we, .upload_word, .upload_data, .upload_strb
    );

    logic               upload_read_en;
    logic        [9:0]  upload_read_pixel;
    logic signed [7:0]  upload_read_data;

    conv1_pool1 #(.FULL_NETWORK(1'b1), .UPLOAD_IMAGE(1'b1), .CONV1_CHANNELS(CONV1_CHANNELS),
                  .CONV2_CHANNELS(CONV2_CHANNELS)) core (
        .clk(aclk), .rst(!aresetn), .start(core_start),
        .image_id(core_upload ? 8'd8 : {5'd0, core_image_id}),
        .busy, .done(core_done), .error(core_error), .cycle_count(core_cycles),
        .activation_read_en(1'b0), .activation_read_addr('0), .activation_read_data(),
        .prediction(core_prediction), .logit(core_logit),
        .upload_read_en, .upload_read_pixel, .upload_read_data
    );

    // INT8 image for the CNN: 32-bit byte-write port from AXI, byte read with one-cycle latency
    logic [31:0] int8_ram [0:255];
    logic [31:0] int8_word;
    logic [1:0]  int8_lane;
    always_ff @(posedge aclk) begin
        if (upload_int8_we)
            for (int i = 0; i < 4; i++)
                if (upload_strb[i]) int8_ram[upload_word][8*i +: 8] <= upload_data[8*i +: 8];
        if (upload_read_en) begin
            int8_word <= int8_ram[upload_read_pixel[9:2]];
            int8_lane <= upload_read_pixel[1:0];
        end
    end
    assign upload_read_data = int8_word[8*int8_lane +: 8];

    // Grayscale image for the display: written on aclk, read on pix_clk
    (* ram_style = "block" *) logic [31:0] gray_ram [0:255];
    logic [31:0] gray_word;
    logic [1:0]  gray_lane;
    always_ff @(posedge aclk)
        if (upload_gray_we)
            for (int i = 0; i < 4; i++)
                if (upload_strb[i]) gray_ram[upload_word][8*i +: 8] <= upload_data[8*i +: 8];
    always_ff @(posedge pix_clk) begin
        gray_word <= gray_ram[pix_addr[9:2]];
        gray_lane <= pix_addr[1:0];
    end
    assign pix_gray = gray_word[8*gray_lane +: 8];

    // Result latch for the displays (the register file keeps its own copy for software)
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            result_valid <= 1'b0;
            result_id <= '0;
            prediction <= '0;
            cycle_count <= '0;
        end else if (core_done) begin
            result_valid <= 1'b1;
            result_id <= core_upload ? 4'd8 : {1'b0, core_image_id};
            prediction <= core_prediction;
            cycle_count <= core_cycles;
        end
    end
endmodule
