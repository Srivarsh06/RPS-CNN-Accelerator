`timescale 1ns/1ps
// 640x480 @ 60 Hz video for the HDMI demo (25 MHz pixel clock, 800x525 total).
// Draws the selected 32x32 grayscale image scaled 8x, a "RPS-CNN" title, and one
// labeled row per class: the predicted class filled green, the true class outlined yellow.
// Two-cycle latency: counters -> (ROM read, stage 1) -> registered outputs.
module video_overlay #(
    parameter INIT_FILE = "images_gray.mem"
) (
    input  logic       clk,            // pixel clock
    input  logic       rst,
    input  logic [2:0] image_id,
    input  logic [1:0] prediction,
    input  logic [1:0] truth,
    input  logic       result_valid,   // prediction/truth are meaningful
    output logic       hsync,          // active low
    output logic       vsync,          // active low
    output logic       vde,            // active video
    output logic [7:0] red,
    output logic [7:0] green,
    output logic [7:0] blue
);
    localparam int H_ACTIVE = 640, H_SYNC_START = 656, H_SYNC_END = 752, H_TOTAL = 800;
    localparam int V_ACTIVE = 480, V_SYNC_START = 490, V_SYNC_END = 492, V_TOTAL = 525;

    // Layout. Text glyphs are 5x7 drawn at 4x in 32-pixel cells (8 characters = 256 px).
    localparam int IMG_X = 32, IMG_Y = 112;                 // 256x256 image (8x scale)
    localparam int PANEL_X = 320, PANEL_W = 304, ROW_Y = 112; // rows: 48 tall, every 64 px
    localparam int TEXT_X = 336, TEXT_DY = 10;
    localparam int TITLE_X = 208, TITLE_Y = 40;

    localparam logic [63:0] CLASS_NAMES [4] = '{"ROCK    ", "PAPER   ", "SCISSORS", "NONE    "};
    localparam logic [63:0] TITLE = "RPS-CNN ";

    // Stage 0: raster counters and image ROM address
    logic [9:0] x, y;
    always_ff @(posedge clk) begin
        if (rst) begin
            x <= '0;
            y <= '0;
        end else if (x == H_TOTAL-1) begin
            x <= '0;
            y <= (y == V_TOTAL-1) ? '0 : y + 1;
        end else begin
            x <= x + 1;
        end
    end

    wire [9:0] ix = x - 10'(IMG_X);
    wire [9:0] iy = y - 10'(IMG_Y);
    logic [7:0] gray;
    sync_model_rom #(.INIT_FILE(INIT_FILE), .ROM_STYLE("block")) image_rom (
        .clk, .en(1'b1), .addr({image_id, iy[7:3], ix[7:3]}), .data(gray)
    );

    // Stage 1: registered position and sync, aligned with the ROM output
    logic [9:0] x1, y1;
    logic       hs1, vs1, de1;
    always_ff @(posedge clk) begin
        x1  <= x;
        y1  <= y;
        hs1 <= !(x >= H_SYNC_START && x < H_SYNC_END);
        vs1 <= !(y >= V_SYNC_START && y < V_SYNC_END);
        de1 <= (x < H_ACTIVE) && (y < V_ACTIVE);
    end

    wire in_image = x1 >= IMG_X && x1 < IMG_X+256 && y1 >= IMG_Y && y1 < IMG_Y+256;
    wire in_frame = x1 >= IMG_X-3 && x1 < IMG_X+259 && y1 >= IMG_Y-3 && y1 < IMG_Y+259;

    // Class rows
    wire [9:0] ry = y1 - 10'(ROW_Y);
    wire [1:0] row = ry[7:6];
    wire [5:0] row_dy = ry[5:0];
    wire in_row = y1 >= ROW_Y && ry < 256 && row_dy < 48 && x1 >= PANEL_X && x1 < PANEL_X+PANEL_W;
    wire on_border = row_dy < 3 || row_dy >= 45 || x1 < PANEL_X+3 || x1 >= PANEL_X+PANEL_W-3;

    // Text: column within the 8-character string, then glyph pixel
    wire [9:0] tx = x1 - 10'(TEXT_X);
    wire [5:0] text_dy = row_dy - 6'(TEXT_DY);
    wire row_text = x1 >= TEXT_X && tx < 256 && row_dy >= TEXT_DY && row_dy < TEXT_DY+28 &&
                    glyph_pixel(CLASS_NAMES[row][63 - 8*tx[7:5] -: 8], text_dy[4:2], tx[4:2]);

    wire [9:0] ttx = x1 - 10'(TITLE_X);
    wire [9:0] tty = y1 - 10'(TITLE_Y);
    wire title_text = x1 >= TITLE_X && ttx < 256 && y1 >= TITLE_Y && tty < 28 &&
                      glyph_pixel(TITLE[63 - 8*ttx[7:5] -: 8], tty[4:2], ttx[4:2]);

    logic [23:0] rgb;
    always_comb begin
        if (!de1)                                             rgb = 24'h000000;
        else if (title_text)                                  rgb = 24'hFFFFFF;
        else if (in_image)                                    rgb = {gray, gray, gray};
        else if (in_frame)                                    rgb = 24'h808080;
        else if (in_row && row_text)                          rgb = 24'hFFFFFF;
        else if (in_row && result_valid && row == truth && on_border) rgb = 24'hFFD000;
        else if (in_row && result_valid && row == prediction) rgb = 24'h00A000;
        else if (in_row)                                      rgb = 24'h303030;
        else                                                  rgb = 24'h101020;
    end

    // Stage 2: registered outputs
    always_ff @(posedge clk) begin
        hsync <= hs1;
        vsync <= vs1;
        vde   <= de1;
        {red, green, blue} <= rgb;
    end

    // One pixel of a 5x7 glyph; gx 5-7 and gy 7 are the spacing between characters.
    function automatic logic glyph_pixel(input logic [7:0] c, input logic [2:0] gy, input logic [2:0] gx);
        logic [34:0] g;
        case (c)
            "A": g = 35'b01110_10001_10001_11111_10001_10001_10001;
            "C": g = 35'b01110_10001_10000_10000_10000_10001_01110;
            "E": g = 35'b11111_10000_10000_11110_10000_10000_11111;
            "I": g = 35'b01110_00100_00100_00100_00100_00100_01110;
            "K": g = 35'b10001_10010_10100_11000_10100_10010_10001;
            "N": g = 35'b10001_11001_10101_10011_10001_10001_10001;
            "O": g = 35'b01110_10001_10001_10001_10001_10001_01110;
            "P": g = 35'b11110_10001_10001_11110_10000_10000_10000;
            "R": g = 35'b11110_10001_10001_11110_10100_10010_10001;
            "S": g = 35'b01111_10000_10000_01110_00001_00001_11110;
            "-": g = 35'b00000_00000_00000_11111_00000_00000_00000;
            default: g = '0;
        endcase
        if (gy > 6 || gx > 4) return 1'b0;
        return g[34 - 5*gy - gx];
    endfunction
endmodule
