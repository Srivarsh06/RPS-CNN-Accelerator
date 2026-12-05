`timescale 1ns/1ps

module inference_axi_lite #(
    parameter integer ADDR_WIDTH = 12,  // Must be at least 6; addresses are offsets.
    // Uploaded-image extension (off by default). Adds image ID 8 and two write-only
    // windows, 4 pixels per word with pixel 4k+i in byte lane i:
    //   0x400-0x7FF  INT8 pixels for the CNN   0x800-0xBFF  grayscale pixels for display
    // Window writes return OKAY while idle and SLVERR (ignored) while busy or misaligned.
    // Needs ADDR_WIDTH >= 12.
    parameter bit UPLOAD_IMAGE = 1'b0
) (
    input  logic                  aclk,
    input  logic                  aresetn,
    input  logic [ADDR_WIDTH-1:0] s_axi_awaddr,
    input  logic [2:0]            s_axi_awprot,
    input  logic                  s_axi_awvalid,
    output wire                   s_axi_awready,
    input  logic [31:0]           s_axi_wdata,
    input  logic [3:0]            s_axi_wstrb,
    input  logic                  s_axi_wvalid,
    output wire                   s_axi_wready,
    output logic [1:0]            s_axi_bresp,
    output logic                  s_axi_bvalid,
    input  logic                  s_axi_bready,
    input  logic [ADDR_WIDTH-1:0] s_axi_araddr,
    input  logic [2:0]            s_axi_arprot,
    input  logic                  s_axi_arvalid,
    output wire                   s_axi_arready,
    output logic [31:0]           s_axi_rdata,
    output logic [1:0]            s_axi_rresp,
    output logic                  s_axi_rvalid,
    input  logic                  s_axi_rready,

    output wire                   core_start,
    output wire  [2:0]            core_image_id,
    input  logic                  core_done,
    input  logic                  core_error,
    input  logic [1:0]            core_prediction,
    input  logic signed [31:0]    core_logit [0:3],

    output wire                   core_upload,     // selected ID is the uploaded image
    output wire                   upload_int8_we,
    output wire                   upload_gray_we,
    output wire  [7:0]            upload_word,     // pixel / 4
    output wire  [31:0]           upload_data,
    output wire  [3:0]            upload_strb
);
    localparam logic [ADDR_WIDTH-1:0] CONTROL     = 'h00;
    localparam logic [ADDR_WIDTH-1:0] STATUS      = 'h04;
    localparam logic [ADDR_WIDTH-1:0] IMAGE_ID    = 'h08;
    localparam logic [ADDR_WIDTH-1:0] PREDICTION  = 'h0c;
    localparam logic [ADDR_WIDTH-1:0] LOGIT_ROCK  = 'h10;
    localparam logic [ADDR_WIDTH-1:0] LOGIT_PAPER = 'h14;
    localparam logic [ADDR_WIDTH-1:0] LOGIT_SCISSORS = 'h18;
    localparam logic [ADDR_WIDTH-1:0] LOGIT_NONE  = 'h1c;
    localparam logic [ADDR_WIDTH-1:0] CYCLE_COUNT = 'h20;
    localparam logic [1:0] OKAY = 2'b00, SLVERR = 2'b10;
    localparam logic [7:0] NUM_IDS = UPLOAD_IMAGE ? 8'd9 : 8'd8;

    logic aw_pending, w_pending;
    logic [ADDR_WIDTH-1:0] write_addr;
    logic [7:0] write_byte, image_id;
    logic write_low_byte;
    logic [31:0] write_data;
    logic [3:0] write_strb;
    logic busy, done, error;
    logic [1:0] prediction;
    logic signed [31:0] logit [0:3];
    logic [31:0] elapsed, cycle_count;
    wire [31:0] elapsed_next = elapsed + 32'd1;

    // Independent AW/W holding registers. Allow one outstanding response per direction.
    assign s_axi_awready = aresetn && !aw_pending && !s_axi_bvalid;
    assign s_axi_wready  = aresetn && !w_pending  && !s_axi_bvalid;
    assign s_axi_arready = aresetn && !s_axi_rvalid;
    wire write_commit = aw_pending && w_pending && !s_axi_bvalid;
    wire start_request = write_commit && write_addr == CONTROL && write_low_byte && write_byte[0];
    assign core_start = aresetn && start_request && !busy && image_id < NUM_IDS;
    assign core_image_id = image_id[2:0];

    wire [ADDR_WIDTH-1:0] window = write_addr >> 10;
    wire window_write = UPLOAD_IMAGE && write_commit && write_addr[1:0] == 2'b00 &&
                        (window == 1 || window == 2);
    assign core_upload = UPLOAD_IMAGE && image_id == 8'd8;
    assign upload_int8_we = window_write && !busy && window == 1;
    assign upload_gray_we = window_write && !busy && window == 2;
    assign upload_word = 8'(write_addr >> 2);
    assign upload_data = write_data;
    assign upload_strb = write_strb;

    // AWPROT and ARPROT are accepted without access restrictions.
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            aw_pending <= 1'b0;
            w_pending <= 1'b0;
            write_addr <= '0;
            write_byte <= '0;
            write_low_byte <= 1'b0;
            write_data <= '0;
            write_strb <= '0;
            s_axi_bvalid <= 1'b0;
            s_axi_bresp <= OKAY;
            s_axi_rvalid <= 1'b0;
            s_axi_rdata <= '0;
            s_axi_rresp <= OKAY;
            image_id <= '0;
            busy <= 1'b0;
            done <= 1'b0;
            error <= 1'b0;
            prediction <= '0;
            elapsed <= '0;
            cycle_count <= '0;
            for (int lane = 0; lane < 4; lane++)
                logit[lane] <= '0;
        end else begin
            if (s_axi_awready && s_axi_awvalid) begin
                aw_pending <= 1'b1;
                write_addr <= s_axi_awaddr;
            end
            if (s_axi_wready && s_axi_wvalid) begin
                w_pending <= 1'b1;
                write_byte <= s_axi_wdata[7:0];
                write_low_byte <= s_axi_wstrb[0];
                write_data <= s_axi_wdata;
                write_strb <= s_axi_wstrb;
            end
            if (s_axi_bready)
                s_axi_bvalid <= 1'b0;

            if (write_commit) begin
                aw_pending <= 1'b0;
                w_pending <= 1'b0;
                s_axi_bvalid <= 1'b1;
                s_axi_bresp <= OKAY;
                if (window_write)
                    s_axi_bresp <= busy ? SLVERR : OKAY;
                else case (write_addr)
                    CONTROL: begin
                        if (start_request && !busy && image_id >= NUM_IDS)
                            error <= 1'b1;
                    end
                    STATUS: begin
                        if (write_low_byte && write_byte[1])
                            done <= 1'b0;
                        if (write_low_byte && write_byte[2])
                            error <= 1'b0;
                    end
                    IMAGE_ID: begin
                        if (write_low_byte && !busy)
                            image_id <= write_byte;
                    end
                    default: s_axi_bresp <= SLVERR;
                endcase
            end

            if (s_axi_rready)
                s_axi_rvalid <= 1'b0;
            if (s_axi_arready && s_axi_arvalid) begin
                s_axi_rvalid <= 1'b1;
                s_axi_rresp <= OKAY;
                case (s_axi_araddr)
                    STATUS:     s_axi_rdata <= {29'd0, error, done, busy};
                    IMAGE_ID:   s_axi_rdata <= {24'd0, image_id};
                    PREDICTION: s_axi_rdata <= {30'd0, prediction};
                    LOGIT_ROCK: s_axi_rdata <= logit[0];
                    LOGIT_PAPER: s_axi_rdata <= logit[1];
                    LOGIT_SCISSORS: s_axi_rdata <= logit[2];
                    LOGIT_NONE: s_axi_rdata <= logit[3];
                    CYCLE_COUNT: s_axi_rdata <= cycle_count;
                    default: begin
                        s_axi_rdata <= '0;
                        s_axi_rresp <= SLVERR;
                    end
                endcase
            end

            if (core_start) begin
                busy <= 1'b1;
                done <= 1'b0;
                error <= 1'b0;
                elapsed <= '0;
            end else if (busy) begin
                elapsed <= elapsed_next;
                if (core_done || core_error) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    error <= core_error;
                    prediction <= core_prediction;
                    cycle_count <= elapsed_next;
                    for (int lane = 0; lane < 4; lane++)
                        logit[lane] <= core_logit[lane];
                end
            end
        end
    end
endmodule
