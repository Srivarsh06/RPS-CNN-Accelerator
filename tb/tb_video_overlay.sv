`timescale 1ns/1ps
// One full 640x480 frame of video_overlay: sync timing, every one of the 65,536 image
// pixels against images_gray.mem, and the class-row highlight, outline, and text.
// Image 5 is a misclassification (true paper, predicted rock), so the predicted and
// true rows differ. A second instance runs in game mode on an uploaded image (image 6's
// pixels fed through the upload port), with no known truth.
module tb_video_overlay;
    localparam int ID = 5, PRED = 0, TRUTH = 1;
    localparam int UP_ID = 6, UP_PRED = 2;
    // Game: player paper, FPGA scissors, FPGA wins, scores 03 and 12
    localparam logic [23:0] GAME = {8'h12, 8'h03, 1'b1, 1'b0, 2'd2, 2'd1, 2'd2};

    logic clk = 0, rst = 1;
    int errors = 0;
    always #20 clk = ~clk;   // 25 MHz

    logic       hsync, vsync, vde;
    logic [7:0] red, green, blue;
    video_overlay dut (
        .clk, .rst, .image_id(3'(ID)), .show_upload(1'b0), .upload_pixel(), .upload_gray(8'd0),
        .prediction(2'(PRED)), .truth(2'(TRUTH)), .truth_valid(1'b1), .result_valid(1'b1), .game(24'd0),
        .hsync, .vsync, .vde, .red, .green, .blue
    );

    logic [9:0] upload_pixel;
    logic [7:0] upload_gray, red2, green2, blue2;
    video_overlay game_dut (
        .clk, .rst, .image_id(3'd0), .show_upload(1'b1), .upload_pixel, .upload_gray,
        .prediction(2'(UP_PRED)), .truth(2'(UP_PRED)), .truth_valid(1'b0), .result_valid(1'b1), .game(GAME),
        .hsync(), .vsync(), .vde(), .red(red2), .green(green2), .blue(blue2)
    );

    logic [7:0] gray [0:8191];
    initial $readmemh("images_gray.mem", gray);
    always @(posedge clk) upload_gray <= gray[UP_ID*1024 + upload_pixel];   // one-cycle RAM

    task automatic expect_game(input int px, input int py, input logic [23:0] want, input string what);
        if ({red2, green2, blue2} !== want) begin
            errors++;
            if (errors <= 10) $display("MISMATCH game %s at (%0d,%0d): got %06h exp %06h", what, px, py, {red2, green2, blue2}, want);
        end
    endtask

    task automatic expect_rgb(input int px, input int py, input logic [23:0] want, input string what);
        if ({red, green, blue} !== want) begin
            errors++;
            if (errors <= 10) $display("MISMATCH %s at (%0d,%0d): got %06h exp %06h", what, px, py, {red, green, blue}, want);
        end
    endtask

    initial begin
        int px, py, de_count, hs_falls, image_checked, row_checks;
        logic prev_de, prev_hs;

        repeat (4) @(posedge clk); #1 rst = 0;
        // Align to the start of a frame: the end of the first vsync pulse.
        @(negedge vsync); @(posedge vsync);
        wait (vde); @(negedge clk);

        px = 0; py = 0; de_count = 0; hs_falls = 0; image_checked = 0; row_checks = 0;
        prev_de = 1; prev_hs = hsync;
        // Walk exactly one frame (800 x 525 pixel clocks) starting at pixel (0,0).
        for (int i = 0; i < 800*525; i++) begin
            if (prev_hs && !hsync) hs_falls++;
            if (vde) begin
                de_count++;
                if (px >= 32 && px < 288 && py >= 112 && py < 368) begin
                    expect_rgb(px, py, {3{gray[ID*1024 + ((py-112)/8)*32 + (px-32)/8]}}, "image");
                    expect_game(px, py, {3{gray[UP_ID*1024 + ((py-112)/8)*32 + (px-32)/8]}}, "uploaded image");
                    image_checked++;
                end
                // Spot checks (row r spans y = 112 + 64r .. +47, x = 320 .. 623)
                if (px == 600 && py == 112+24)  begin expect_rgb(px, py, 24'h00A000, "predicted row fill"); row_checks++; end
                if (px == 322 && py == 176+20)  begin expect_rgb(px, py, 24'hFFD000, "true row outline");   row_checks++; end
                if (px == 600 && py == 176+24)  begin expect_rgb(px, py, 24'h303030, "true row fill");      row_checks++; end
                if (px == 600 && py == 240+24)  begin expect_rgb(px, py, 24'h303030, "other row fill");     row_checks++; end
                if (px == 337 && py == 112+11)  begin expect_rgb(px, py, 24'hFFFFFF, "ROCK text 'R'");      row_checks++; end
                if (px == 353 && py == 112+11)  begin expect_rgb(px, py, 24'h00A000, "gap in 'R'");         row_checks++; end
                if (px == 193 && py == 41)      begin expect_rgb(px, py, 24'hFFFFFF, "title 'R'");          row_checks++; end
                if (px == 10 && py == 10)       begin expect_rgb(px, py, 24'h101020, "background");         row_checks++; end
                if (px == 65 && py == 393)      begin expect_rgb(px, py, 24'h101020, "no game text");       row_checks++; end
                // Game instance: predicted row 2 green, no truth outline, outcome and score text
                if (px == 600 && py == 240+24)  begin expect_game(px, py, 24'h00A000, "predicted row fill"); row_checks++; end
                if (px == 322 && py == 240+20)  begin expect_game(px, py, 24'h00A000, "no truth outline");   row_checks++; end
                if (px == 161 && py == 41)      begin expect_game(px, py, 24'hFFFFFF, "title 'F' of FPGA WINS"); row_checks++; end
                if (px == 65 && py == 393)      begin expect_game(px, py, 24'hFFFFFF, "line 1 'Y'");         row_checks++; end
                if (px == 73 && py == 393)      begin expect_game(px, py, 24'h101020, "gap in 'Y'");         row_checks++; end
                if (px == 545 && py == 393)     begin expect_game(px, py, 24'hFFFFFF, "player score '3'");   row_checks++; end
                if (px == 521 && py == 433)     begin expect_game(px, py, 24'hFFFFFF, "FPGA score '1'");     row_checks++; end
                if (px == 517 && py == 433)     begin expect_game(px, py, 24'h101020, "gap in '1'");         row_checks++; end
                px++;
            end else if (prev_de) begin
                px = 0;
                py++;
            end
            prev_de = vde;
            prev_hs = hsync;
            @(negedge clk);
        end

        if (de_count != 640*480)   begin errors++; $display("active pixels: got %0d exp %0d", de_count, 640*480); end
        if (hs_falls != 525)       begin errors++; $display("hsync pulses: got %0d exp 525", hs_falls); end
        if (image_checked != 65536) begin errors++; $display("image pixels checked: %0d", image_checked); end
        if (row_checks != 17)      begin errors++; $display("spot checks hit: %0d of 17", row_checks); end

        if (errors == 0) $display("PASS: video_overlay frame timing, 65536 stored and uploaded image pixels, class rows, and game text match");
        else             $fatal(1, "FAIL: %0d video_overlay mismatches", errors);
        $finish;
    end
endmodule
