`timescale 1ns/1ps
// Urbana board top: MicroBlaze + UART controls the CNN accelerator, results on HDMI.
//   UART     115200 8N1 over the board's USB port; the laptop sends images and commands
//            (python/fpga_client.py, protocol in sw/rps_app/src/main.c)
//   BTN0     reset (MicroBlaze and CNN)
//   HDMI     the image last classified (stored image or uploaded photo, 8x), the four
//            classes with the prediction in green (and the true class outlined yellow for
//            stored images), and in game mode the outcome, both moves, and the score
//   HEX A    image ID (U = uploaded), then the predicted class letter (r/P/S/n)
//   HEX B    inference latency in cycles (hex; 0x5071 = 20,593)
//   LED3-0   predicted class (one-hot)   LED13 game mode   LED14 result valid   LED15 busy
// Clocks: clk_wiz_0 makes 100 MHz (MicroBlaze, AXI, CNN), 25 MHz (pixel) and 125 MHz (TMDS).
module mb_cnn_top (
    input  logic        Clk,
    input  logic        reset_rtl_0,
    input  logic        uart_rtl_0_rxd,
    output logic        uart_rtl_0_txd,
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

    logic clk_100MHz, clk_25MHz, clk_125MHz, locked;
    clk_wiz_0 clk_wiz (
        .clk_in1(Clk), .reset(1'b0), .locked,
        .clk_out1(clk_25MHz), .clk_out2(clk_125MHz), .clk_out3(clk_100MHz)
    );

    // ---------------- 100 MHz processor domain ----------------
    logic        cnn_aresetn;
    logic [31:0] awaddr, araddr, wdata, rdata;
    logic [2:0]  awprot, arprot;
    logic [3:0]  wstrb;
    logic [1:0]  bresp, rresp;
    logic        awvalid, awready, wvalid, wready, bvalid, bready;
    logic        arvalid, arready, rvalid, rready;
    logic [23:0] game;

    mb_block_wrapper mb (
        .clk_100MHz, .reset_rtl_0, .locked, .cnn_aresetn,
        .uart_rtl_0_rxd, .uart_rtl_0_txd,
        .game_tri_o(game),
        .cnn_axi_awaddr(awaddr), .cnn_axi_awprot(awprot), .cnn_axi_awvalid(awvalid), .cnn_axi_awready(awready),
        .cnn_axi_wdata(wdata), .cnn_axi_wstrb(wstrb), .cnn_axi_wvalid(wvalid), .cnn_axi_wready(wready),
        .cnn_axi_bresp(bresp), .cnn_axi_bvalid(bvalid), .cnn_axi_bready(bready),
        .cnn_axi_araddr(araddr), .cnn_axi_arprot(arprot), .cnn_axi_arvalid(arvalid), .cnn_axi_arready(arready),
        .cnn_axi_rdata(rdata), .cnn_axi_rresp(rresp), .cnn_axi_rvalid(rvalid), .cnn_axi_rready(rready)
    );

    logic        busy, result_valid;
    logic [3:0]  result_id;
    logic [1:0]  prediction;
    logic [31:0] cycle_count;
    logic [9:0]  pix_addr;
    logic [7:0]  pix_gray;

    cnn_upload_system cnn (
        .aclk(clk_100MHz), .aresetn(cnn_aresetn),
        .s_axi_awaddr(awaddr[11:0]), .s_axi_awprot(awprot), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(wstrb), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr[11:0]), .s_axi_arprot(arprot), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .busy, .result_valid, .result_id, .prediction, .cycle_count,
        .pix_clk(clk_25MHz), .pix_addr, .pix_gray
    );

    always_comb begin
        led = '0;
        if (result_valid) led[prediction] = 1'b1;
        led[13] = game[7];
        led[14] = result_valid;
        led[15] = busy;
    end

    // HEX displays (digit 0 = leftmost). Segment bits: {dp, g, f, e, d, c, b, a}.
    localparam logic [7:0] SEG_DASH = 8'h40, SEG_BLANK = 8'h00, SEG_U = 8'h3E;
    localparam logic [7:0] CLASS_SEG [4] = '{8'h50, 8'h73, 8'h6D, 8'h54};  // r P S n
    logic [7:0] digA [4];
    logic [7:0] digB [4];
    always_comb begin
        if (result_valid) digA = '{result_id[3] ? SEG_U : hex_to_seg(result_id), SEG_BLANK, SEG_BLANK,
                                   CLASS_SEG[prediction]};
        else              digA = '{SEG_DASH, SEG_DASH, SEG_DASH, SEG_DASH};
        for (int i = 0; i < 4; i++) digB[i] = hex_to_seg(cycle_count[15-4*i -: 4]);
    end

    seg_display hexA (.clk(clk_100MHz), .rst(!cnn_aresetn), .seg(digA), .hex_seg(hex_segA), .hex_grid(hex_gridA));
    seg_display hexB (.clk(clk_100MHz), .rst(!cnn_aresetn), .seg(digB), .hex_seg(hex_segB), .hex_grid(hex_gridB));

    // ---------------- 25 MHz pixel domain ----------------
    logic [1:0] pix_rst_sync;
    logic       pix_rst;
    always_ff @(posedge clk_25MHz) pix_rst_sync <= {pix_rst_sync[0], !locked};
    assign pix_rst = pix_rst_sync[1];

    // The result and game word change at most a few times a second, so a two-flop
    // synchronizer is enough; the pixel-domain copy only updates when two consecutive
    // synchronized samples agree, so a word caught mid-change is never displayed.
    (* ASYNC_REG = "TRUE" *) logic [30:0] cdc_meta, cdc_sync;
    logic [30:0] cdc_prev, pix_status;
    always_ff @(posedge clk_25MHz) begin
        cdc_meta <= {game, result_valid, result_id, prediction};
        cdc_sync <= cdc_meta;
        cdc_prev <= cdc_sync;
        if (pix_rst)                    pix_status <= '0;
        else if (cdc_sync == cdc_prev)  pix_status <= cdc_sync;
    end
    wire [23:0] pix_game  = pix_status[30:7];
    wire        pix_valid = pix_status[6];
    wire [3:0]  pix_id    = pix_status[5:2];
    wire [1:0]  pix_pred  = pix_status[1:0];

    logic       hsync, vsync, vde;
    logic [7:0] red, green, blue;
    video_overlay video (
        .clk(clk_25MHz), .rst(pix_rst),
        .image_id(pix_id[2:0]), .show_upload(pix_id[3]), .upload_pixel(pix_addr), .upload_gray(pix_gray),
        .prediction(pix_pred), .truth(TRUTH[pix_id[2:0]]), .truth_valid(!pix_id[3]),
        .result_valid(pix_valid), .game(pix_game),
        .hsync, .vsync, .vde, .red, .green, .blue
    );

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
