`timescale 1ns/1ps
// 640x480 @ 60 Hz video for the HDMI demo (25 MHz pixel clock, 800x525 total).
// Draws the selected 32x32 grayscale image scaled 8x, a title, and one labeled row per
// class: the predicted class filled green, the true class (when known) outlined yellow.
// In game mode the title shows the round's outcome and two lines below show each side's
// move and score.
// Two-cycle latency: counters -> (ROM read, stage 1) -> registered outputs.
module video_overlay #(
    parameter INIT_FILE = "images_gray.mem"
) (
    input  logic        clk,            // pixel clock
    input  logic        rst,
    input  logic [2:0]  image_id,       // stored image shown when !show_upload
    input  logic        show_upload,    // show the uploaded image instead
    output logic [9:0]  upload_pixel,   // uploaded-image read address (row * 32 + col)
    input  logic [7:0]  upload_gray,    // its pixel, one cycle after upload_pixel
    input  logic [1:0]  prediction,
    input  logic [1:0]  truth,
    input  logic        truth_valid,    // outline the true class
    input  logic        result_valid,   // prediction/truth are meaningful
    // Game status: [1:0] FPGA move, [3:2] player move, [5:4] outcome (0 no hand,
    // 1 player wins, 2 FPGA wins, 3 tie), [7] game mode, [15:8] player score (BCD),
    // [23:16] FPGA score (BCD)
    input  logic [23:0] game,
    output logic        hsync,          // active low
    output logic        vsync,          // active low
    output logic        vde,            // active video
    output logic [7:0]  red,
    output logic [7:0]  green,
    output logic [7:0]  blue
);
    localparam int H_ACTIVE = 640, H_SYNC_START = 656, H_SYNC_END = 752, H_TOTAL = 800;
    localparam int V_ACTIVE = 480, V_SYNC_START = 490, V_SYNC_END = 492, V_TOTAL = 525;

    // Layout. Text glyphs are 5x7 drawn at 4x in 32-pixel cells.
    localparam int IMG_X = 32, IMG_Y = 112;                   // 256x256 image (8x scale)
    localparam int PANEL_X = 320, PANEL_W = 304, ROW_Y = 112; // rows: 48 tall, every 64 px
    localparam int TEXT_X = 336, TEXT_DY = 10;                // 8 characters per row
    localparam int TITLE_X = 128, TITLE_Y = 40;               // 12 characters
    localparam int LINE_X = 64, LINE1_Y = 392, LINE2_Y = 432; // 16 characters each

    localparam logic [63:0] CLASS_NAMES [4] = '{"ROCK    ", "PAPER   ", "SCISSORS", "NONE    "};
    localparam logic [95:0] TITLES [5] = '{"  RPS-CNN   ", "  NO HAND   ", "  YOU WIN   ",
                                           " FPGA WINS  ", "    TIE     "};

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
    assign upload_pixel = {iy[7:3], ix[7:3]};
    logic [7:0] gray;
    sync_model_rom #(.INIT_FILE(INIT_FILE), .ROM_STYLE("block")) image_rom (
        .clk, .en(1'b1), .addr({image_id, iy[7:3], ix[7:3]}), .data(gray)
    );

    // Stage 1: registered position and sync, aligned with the image data
    logic [9:0] x1, y1;
    logic       hs1, vs1, de1, upload1;
    always_ff @(posedge clk) begin
        x1      <= x;
        y1      <= y;
        hs1     <= !(x >= H_SYNC_START && x < H_SYNC_END);
        vs1     <= !(y >= V_SYNC_START && y < V_SYNC_END);
        de1     <= (x < H_ACTIVE) && (y < V_ACTIVE);
        upload1 <= show_upload;
    end
    wire [7:0] pixel_gray = upload1 ? upload_gray : gray;

    wire in_image = x1 >= IMG_X && x1 < IMG_X+256 && y1 >= IMG_Y && y1 < IMG_Y+256;
    wire in_frame = x1 >= IMG_X-3 && x1 < IMG_X+259 && y1 >= IMG_Y-3 && y1 < IMG_Y+259;

    // Class rows
    wire [9:0] ry = y1 - 10'(ROW_Y);
    wire [1:0] row = ry[7:6];
    wire [5:0] row_dy = ry[5:0];
    wire in_row = y1 >= ROW_Y && ry < 256 && row_dy < 48 && x1 >= PANEL_X && x1 < PANEL_X+PANEL_W;
    wire on_border = row_dy < 3 || row_dy >= 45 || x1 < PANEL_X+3 || x1 >= PANEL_X+PANEL_W-3;

    // Game text
    wire       game_mode = game[7];
    wire [1:0] fpga_move = game[1:0], player_move = game[3:2], outcome = game[5:4];
    wire [95:0]  title = TITLES[game_mode ? 3'd1 + outcome : 3'd0];
    wire [127:0] line1 = {"YOU  ", CLASS_NAMES[player_move], " ", bcd_char(game[15:12]), bcd_char(game[11:8])};
    wire [127:0] line2 = {"FPGA ", CLASS_NAMES[fpga_move],   " ", bcd_char(game[23:20]), bcd_char(game[19:16])};

    // Text: find the character cell under the pixel, then its glyph pixel
    logic       text_on;
    logic [9:0] tx, ty;
    always_comb begin
        tx = '0;
        ty = '0;
        text_on = 1'b0;
        if (y1 >= TITLE_Y && y1 < TITLE_Y+28 && x1 >= TITLE_X && x1 < TITLE_X+12*32) begin
            tx = x1 - 10'(TITLE_X);
            ty = y1 - 10'(TITLE_Y);
            text_on = glyph_pixel(title[95 - 8*tx[8:5] -: 8], ty[4:2], tx[4:2]);
        end else if (in_row && x1 >= TEXT_X && x1 < TEXT_X+8*32 && row_dy >= TEXT_DY && row_dy < TEXT_DY+28) begin
            tx = x1 - 10'(TEXT_X);
            ty = {4'd0, row_dy} - 10'(TEXT_DY);
            text_on = glyph_pixel(CLASS_NAMES[row][63 - 8*tx[7:5] -: 8], ty[4:2], tx[4:2]);
        end else if (game_mode && x1 >= LINE_X && x1 < LINE_X+16*32 &&
                     ((y1 >= LINE1_Y && y1 < LINE1_Y+28) || (y1 >= LINE2_Y && y1 < LINE2_Y+28))) begin
            tx = x1 - 10'(LINE_X);
            ty = y1 - 10'(y1 >= LINE2_Y ? LINE2_Y : LINE1_Y);
            text_on = glyph_pixel(y1 >= LINE2_Y ? line2[127 - 8*tx[8:5] -: 8] : line1[127 - 8*tx[8:5] -: 8],
                                  ty[4:2], tx[4:2]);
        end
    end

    logic [23:0] rgb;
    always_comb begin
        if (!de1)                                             rgb = 24'h000000;
        else if (text_on)                                     rgb = 24'hFFFFFF;
        else if (in_image)                                    rgb = {pixel_gray, pixel_gray, pixel_gray};
        else if (in_frame)                                    rgb = 24'h808080;
        else if (in_row && result_valid && truth_valid && row == truth && on_border) rgb = 24'hFFD000;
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

    function automatic logic [7:0] bcd_char(input logic [3:0] d);
        return (d < 10) ? 8'h30 + 8'(d) : "-";
    endfunction

    // One pixel of a 5x7 glyph; gx 5-7 and gy 7 are the spacing between characters.
    function automatic logic glyph_pixel(input logic [7:0] c, input logic [2:0] gy, input logic [2:0] gx);
        logic [34:0] g;
        case (c)
            "A": g = 35'b01110_10001_10001_11111_10001_10001_10001;
            "C": g = 35'b01110_10001_10000_10000_10000_10001_01110;
            "D": g = 35'b11110_10001_10001_10001_10001_10001_11110;
            "E": g = 35'b11111_10000_10000_11110_10000_10000_11111;
            "F": g = 35'b11111_10000_10000_11110_10000_10000_10000;
            "G": g = 35'b01110_10001_10000_10111_10001_10001_01111;
            "H": g = 35'b10001_10001_10001_11111_10001_10001_10001;
            "I": g = 35'b01110_00100_00100_00100_00100_00100_01110;
            "K": g = 35'b10001_10010_10100_11000_10100_10010_10001;
            "N": g = 35'b10001_11001_10101_10011_10001_10001_10001;
            "O": g = 35'b01110_10001_10001_10001_10001_10001_01110;
            "P": g = 35'b11110_10001_10001_11110_10000_10000_10000;
            "R": g = 35'b11110_10001_10001_11110_10100_10010_10001;
            "S": g = 35'b01111_10000_10000_01110_00001_00001_11110;
            "T": g = 35'b11111_00100_00100_00100_00100_00100_00100;
            "U": g = 35'b10001_10001_10001_10001_10001_10001_01110;
            "W": g = 35'b10001_10001_10001_10101_10101_10101_01010;
            "Y": g = 35'b10001_10001_01010_00100_00100_00100_00100;
            "0": g = 35'b01110_10001_10011_10101_11001_10001_01110;
            "1": g = 35'b00100_01100_00100_00100_00100_00100_01110;
            "2": g = 35'b01110_10001_00001_00010_00100_01000_11111;
            "3": g = 35'b11111_00010_00100_00010_00001_10001_01110;
            "4": g = 35'b00010_00110_01010_10010_11111_00010_00010;
            "5": g = 35'b11111_10000_11110_00001_00001_10001_01110;
            "6": g = 35'b00110_01000_10000_11110_10001_10001_01110;
            "7": g = 35'b11111_00001_00010_00100_01000_01000_01000;
            "8": g = 35'b01110_10001_10001_01110_10001_10001_01110;
            "9": g = 35'b01110_10001_10001_01111_00001_00010_01100;
            "-": g = 35'b00000_00000_00000_11111_00000_00000_00000;
            default: g = '0;
        endcase
        if (gy > 6 || gx > 4) return 1'b0;
        return g[34 - 5*gy - gx];
    endfunction
endmodule
