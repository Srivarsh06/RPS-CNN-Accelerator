`timescale 1ns/1ps
// Urbana board top: full CNN inference with HDMI output (Lab 7 video pipeline).
//   SW2-SW0  select one of the 8 exported images; the CNN re-runs on every change
//   BTN0     reset            BTN1  re-run the current image
//   HDMI     the image (8x) and the four classes: predicted = green, true = yellow outline
//   HEX A    image ID, then the predicted class letter (r/P/S/n)
//   HEX B    inference latency in cycles (hex; 0x5071 = 20,593)
//   LED3-0   predicted class (one-hot)   LED14 result valid   LED15 busy
// Clocks: clk_wiz_0 turns the 100 MHz board clock into 100 MHz (CNN), 25 MHz (pixel),
// and 125 MHz (TMDS serializer), so every clock is defined and constrained by the MMCM.
// Lives outside rtl/ because clk_wiz_0 and hdmi_tx_v1_0 only exist in the Vivado project.
module hdmi_demo_top (
    input  logic        Clk,
    input  logic        reset_rtl_0,
    input  logic        run_btn,
    input  logic [2:0]  sw,
    output logic [15:0] led,
    output logic [7:0]  hex_segA,
    output logic [3:0]  hex_gridA,
    output logic [7:0]  hex_segB,
    output logic [3:0]  hex_gridB,
    output logic        hdmi_tmds_clk_p,
    output logic        hdmi_tmds_clk_n,
    output logic [2:0]  hdmi_tmds_data_p,
    output logic [2:0]  hdmi_tmds_data_n
);
    // Ground-truth class of each exported image (mem/milestone_2a/manifest.json "label")
    localparam logic [1:0] TRUTH [8] = '{2'd0, 2'd1, 2'd2, 2'd3, 2'd0, 2'd1, 2'd0, 2'd0};

    // MMCM reset is tied off so the reset button doesn't make the monitor re-sync.
    logic clk_100MHz, clk_25MHz, clk_125MHz, locked;
    clk_wiz_0 clk_wiz (
        .clk_in1(Clk), .reset(1'b0), .locked,
        .clk_out1(clk_25MHz), .clk_out2(clk_125MHz), .clk_out3(clk_100MHz)
    );

    // ---------------- 100 MHz CNN domain ----------------
    // Held in reset until the MMCM locks.
    logic [1:0] rst_sync;
    logic       rst;
    always_ff @(posedge clk_100MHz) rst_sync <= {rst_sync[0], reset_rtl_0 || !locked};
    assign rst = rst_sync[1];

    logic               start, busy, done, error;
    logic        [7:0]  image_id;
    logic        [1:0]  core_prediction;
    logic signed [31:0] logit [0:3];
    logic        [31:0] core_cycle_count;

    full_cnn cnn (
        .clk(clk_100MHz), .rst, .start, .image_id, .busy, .done, .error,
        .prediction(core_prediction), .logit, .cycle_count(core_cycle_count)
    );

    logic        result_valid;
    logic [2:0]  result_id;
    logic [1:0]  prediction;
    logic [31:0] cycle_count;

    demo_control control (
        .clk(clk_100MHz), .rst, .sw, .run_btn,
        .start, .image_id, .busy, .done, .error, .core_prediction, .core_cycle_count,
        .result_valid, .result_id, .prediction, .cycle_count, .run_count()
    );

    always_comb begin
        led = '0;
        if (result_valid) led[prediction] = 1'b1;
        led[14] = result_valid;
        led[15] = busy;
    end

    // HEX displays (digit 0 = leftmost). Segment bits: {dp, g, f, e, d, c, b, a}.
    localparam logic [7:0] SEG_DASH = 8'h40, SEG_BLANK = 8'h00;
    localparam logic [7:0] CLASS_SEG [4] = '{8'h50, 8'h73, 8'h6D, 8'h54};  // r P S n
    logic [7:0] digA [4];
    logic [7:0] digB [4];
    always_comb begin
        if (result_valid) digA = '{hex_to_seg({1'b0, result_id}), SEG_BLANK, SEG_BLANK, CLASS_SEG[prediction]};
        else              digA = '{SEG_DASH, SEG_DASH, SEG_DASH, SEG_DASH};
        for (int i = 0; i < 4; i++) digB[i] = hex_to_seg(cycle_count[15-4*i -: 4]);
    end

    seg_display hexA (.clk(clk_100MHz), .rst, .seg(digA), .hex_seg(hex_segA), .hex_grid(hex_gridA));
    seg_display hexB (.clk(clk_100MHz), .rst, .seg(digB), .hex_seg(hex_segB), .hex_grid(hex_gridB));

    // ---------------- 25 MHz pixel domain ----------------
    logic [1:0] pix_rst_sync;
    logic       pix_rst;
    always_ff @(posedge clk_25MHz) pix_rst_sync <= {pix_rst_sync[0], !locked};
    assign pix_rst = pix_rst_sync[1];

    // The result only changes once per inference, so a two-flop synchronizer is enough;
    // a one-frame mix of old and new bits is invisible.
    (* ASYNC_REG = "TRUE" *) logic [5:0] cdc_meta, cdc_sync;
    always_ff @(posedge clk_25MHz) begin
        cdc_meta <= {result_valid, result_id, prediction};
        cdc_sync <= cdc_meta;
    end
    wire       pix_valid = cdc_sync[5];
    wire [2:0] pix_id    = cdc_sync[4:2];
    wire [1:0] pix_pred  = cdc_sync[1:0];

    logic       hsync, vsync, vde;
    logic [7:0] red, green, blue;
    video_overlay video (
        .clk(clk_25MHz), .rst(pix_rst),
        .image_id(pix_id), .show_upload(1'b0), .upload_pixel(), .upload_gray(8'd0),
        .prediction(pix_pred), .truth(TRUTH[pix_id]), .truth_valid(1'b1), .result_valid(pix_valid), .game(24'd0),
        .hsync, .vsync, .vde, .red, .green, .blue
    );

    // RealDigital VGA-to-HDMI encoder (third_party/realdigital_hdmi_tx), as in Lab 7
    hdmi_tx_v1_0 #(.MODE("HDMI"), .C_RED_WIDTH(8), .C_GREEN_WIDTH(8), .C_BLUE_WIDTH(8)) vga_to_hdmi (
        .pix_clk(clk_25MHz), .pix_clkx5(clk_125MHz), .pix_clk_locked(locked), .rst(pix_rst),
        .red, .green, .blue, .hsync, .vsync, .vde,
        .aux0_din(4'b0), .aux1_din(4'b0), .aux2_din(4'b0), .ade(1'b0),
        .TMDS_CLK_P(hdmi_tmds_clk_p), .TMDS_CLK_N(hdmi_tmds_clk_n),
        .TMDS_DATA_P(hdmi_tmds_data_p), .TMDS_DATA_N(hdmi_tmds_data_n)
    );

    function automatic logic [7:0] hex_to_seg(input logic [3:0] n);
        case (n)
            4'h0: return 8'h3F;  4'h1: return 8'h06;  4'h2: return 8'h5B;  4'h3: return 8'h4F;
            4'h4: return 8'h66;  4'h5: return 8'h6D;  4'h6: return 8'h7D;  4'h7: return 8'h07;
            4'h8: return 8'h7F;  4'h9: return 8'h6F;  4'hA: return 8'h77;  4'hB: return 8'h7C;
            4'hC: return 8'h39;  4'hD: return 8'h5E;  4'hE: return 8'h79;  default: return 8'h71;
        endcase
    endfunction
endmodule
