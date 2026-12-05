`timescale 1ns/1ps
// End-to-end test of the HDMI board top: clk_wiz_0, full_cnn, demo_control, video_overlay,
// and the RealDigital encoder with its OSERDESE2 serializers. The bench samples the three
// serial TMDS data lines, locks onto 10-bit word boundaries using control tokens, decodes
// one full frame (blanking tokens, video guard bands, 8b/10b pixels), and checks:
//   - every decoded pixel equals the RGB that video_overlay produced for that frame
//   - the decoded image equals images_gray.mem for the selected image
//   - the predicted (green) and true (yellow outline) rows match expected_prediction.mem
//   - the LEDs show the prediction
// Needs the Vivado project (clk_wiz_0 simulation model, unisims). Simulates ~32 ms.
module tb_hdmi_demo_top;
    localparam int ID = 5, TRUTH = 1;   // image 5: true paper, misclassified

    logic Clk = 0, reset = 1, run_btn = 0;
    logic [2:0] sw = 3'(ID);
    always #5 Clk = ~Clk;

    logic [15:0] led;
    logic [7:0]  hex_segA, hex_segB;
    logic [3:0]  hex_gridA, hex_gridB;
    logic        tmds_clk_p, tmds_clk_n;
    logic [2:0]  tmds_p, tmds_n;

    hdmi_demo_top dut (
        .Clk, .reset_rtl_0(reset), .run_btn, .sw, .led,
        .hex_segA, .hex_gridA, .hex_segB, .hex_gridB,
        .hdmi_tmds_clk_p(tmds_clk_p), .hdmi_tmds_clk_n(tmds_clk_n),
        .hdmi_tmds_data_p(tmds_p), .hdmi_tmds_data_n(tmds_n)
    );

    logic [7:0] gray [0:8191];
    logic [7:0] expected_pred [0:7];
    initial begin
        $readmemh("images_gray.mem", gray);
        $readmemh("expected_prediction.mem", expected_pred);
    end

    // ---------------- Serial TMDS capture ----------------
    // Bits are 4 ns (250 Mb/s, DDR on the 125 MHz clock), least significant bit first.
    // Sample mid-bit, 2 ns after each serializer clock edge.
    localparam logic [9:0] TOKENS [4] = '{10'b1101010100, 10'b0010101011, 10'b0101010100, 10'b1010101011};
    localparam logic [9:0] GUARD [3] = '{10'b1011001100, 10'b0100110011, 10'b1011001100}; // blue, green, red

    function automatic int token_index(input logic [9:0] w);
        for (int i = 0; i < 4; i++) if (w === TOKENS[i]) return i;
        return -1;
    endfunction

    function automatic logic [7:0] tmds_decode(input logic [9:0] q);
        logic [7:0] d, b;
        b = q[9] ? ~q[7:0] : q[7:0];
        d[0] = b[0];
        for (int i = 1; i < 8; i++) d[i] = q[8] ? (b[i] ^ b[i-1]) : ~(b[i] ^ b[i-1]);
        return d;
    endfunction

    logic [39:0] sr [3];      // last 40 bits per channel, newest at bit 39
    logic        locked = 0;
    int          bit_count = 0;
    logic [9:0]  word [3];    // blue, green, red
    event        word_ev;

    task automatic sample_bit();
        #2;
        for (int c = 0; c < 3; c++) sr[c] = {tmds_p[c], sr[c][39:1]};
        if (!locked) begin
            // Lock when the blue channel shows four consecutive control tokens.
            if (token_index(sr[0][9:0]) >= 0 && token_index(sr[0][19:10]) >= 0 &&
                token_index(sr[0][29:20]) >= 0 && token_index(sr[0][39:30]) >= 0) begin
                locked = 1;
                bit_count = 0;
            end
        end else if (++bit_count == 10) begin
            bit_count = 0;
            for (int c = 0; c < 3; c++) word[c] = sr[c][39:30];
            -> word_ev;
        end
    endtask

    always @(posedge dut.clk_125MHz) if (dut.locked) sample_bit();
    always @(negedge dut.clk_125MHz) if (dut.locked) sample_bit();

    // ---------------- Reference: what video_overlay drove ----------------
    logic [23:0] ref_frame [0:479][0:639];
    logic [23:0] got_frame [0:479][0:639];

    task automatic capture_reference();
        @(negedge dut.vsync);
        @(posedge dut.vsync);
        for (int y = 0; y < 480; y++)
            for (int x = 0; x < 640; x++) begin
                do @(posedge dut.clk_25MHz); while (!dut.vde);
                ref_frame[y][x] = {dut.red, dut.green, dut.blue};
            end
    endtask

    int errors = 0;
    task automatic fail(input string msg);
        errors++;
        if (errors <= 15) $display("ERROR: %s", msg);
    endtask

    task automatic capture_serial();
        int t;
        // Frame start: a vsync token (blue c1 = vsync = 0, active low), then its end.
        do begin @(word_ev); t = token_index(word[0]); end while (!(t >= 0 && t[1] == 1'b0));
        do begin @(word_ev); t = token_index(word[0]); end while (!(t >= 0 && t[1] == 1'b1));
        for (int y = 0; y < 480; y++) begin
            do @(word_ev); while (token_index(word[0]) >= 0);       // skip blanking
            for (int g = 0; g < 2; g++) begin                         // two guard-band characters
                for (int c = 0; c < 3; c++)
                    if (word[c] !== GUARD[c]) fail($sformatf("line %0d guard band %0d channel %0d: %b", y, g, c, word[c]));
                @(word_ev);
            end
            for (int x = 0; x < 640; x++) begin
                if (token_index(word[0]) >= 0) begin
                    fail($sformatf("line %0d ended after %0d pixels", y, x));
                    break;
                end
                got_frame[y][x] = {tmds_decode(word[2]), tmds_decode(word[1]), tmds_decode(word[0])};
                @(word_ev);
            end
            if (token_index(word[0]) < 0) fail($sformatf("line %0d longer than 640 pixels", y));
        end
    endtask

    initial begin
        int pred, mismatches, image_mismatches;
        logic [23:0] pixel;

        #1000 reset = 0;
        fork
            wait (dut.result_valid);
            begin #2ms; $fatal(1, "TIMEOUT: no CNN result (MMCM lock %0b)", dut.locked); end
        join_any
        disable fork;
        if (!locked) fail("no TMDS word lock by the first result");
        pred = expected_pred[ID];
        $display("CNN result: image %0d -> class %0d (expected %0d), %0d cycles",
                 dut.result_id, dut.prediction, pred, dut.cycle_count);
        if (dut.result_id != ID || dut.prediction != pred || dut.cycle_count != 20593)
            fail("CNN result does not match");

        // Both captures cover the same frame; the serial one trails by the encoder latency.
        fork
            begin
                fork
                    capture_reference();
                    capture_serial();
                join
            end
            begin #40ms; $fatal(1, "TIMEOUT: frame capture did not finish"); end
        join_any
        disable fork;

        mismatches = 0;
        for (int y = 0; y < 480; y++)
            for (int x = 0; x < 640; x++)
                if (got_frame[y][x] !== ref_frame[y][x]) begin
                    mismatches++;
                    if (mismatches <= 5)
                        fail($sformatf("pixel (%0d,%0d): decoded %06h, video_overlay %06h", x, y, got_frame[y][x], ref_frame[y][x]));
                end

        image_mismatches = 0;
        for (int y = 112; y < 368; y++)
            for (int x = 32; x < 288; x++) begin
                pixel = {3{gray[ID*1024 + ((y-112)/8)*32 + (x-32)/8]}};
                if (got_frame[y][x] !== pixel) image_mismatches++;
            end
        if (image_mismatches != 0) fail($sformatf("%0d decoded image pixels differ from images_gray.mem", image_mismatches));

        if (got_frame[112+64*pred+24][600] !== 24'h00A000) fail("predicted class row is not green");
        if (got_frame[112+64*TRUTH+20][322] !== 24'hFFD000) fail("true class row is not outlined yellow");
        if (led !== (16'h4000 | (16'h1 << pred))) fail($sformatf("LEDs %04h", led));

        $display("decoded 307200 pixels: %0d differ from video_overlay, %0d image pixels differ from the ROM",
                 mismatches, image_mismatches);
        if (errors == 0)
            $display("PASS: HDMI output decodes to the expected frame (image %0d, class %0d) end to end", ID, pred);
        else
            $fatal(1, "FAIL: %0d HDMI end-to-end errors", errors);
        $finish;
    end
endmodule
