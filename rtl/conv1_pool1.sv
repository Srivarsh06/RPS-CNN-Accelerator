`timescale 1ns/1ps

module conv1_pool1 #(
    parameter bit TWO_LAYERS = 1'b0,
    parameter bit FULL_NETWORK = 1'b0,
    // Accept image ID 8 and read its INT8 pixels from the upload port instead of the
    // image ROM. The port has the ROM's timing: data one cycle after an enabled read.
    parameter bit UPLOAD_IMAGE = 1'b0
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic        [7:0]  image_id,
    output logic               busy,
    output logic               done,
    output logic               error,
    output logic        [31:0] cycle_count,
    input  logic               activation_read_en,
    input  logic        [10:0] activation_read_addr,
    output wire signed  [7:0]  activation_read_data,
    output logic        [1:0]  prediction,
    output logic signed [31:0] logit [0:3],
    output wire                upload_read_en,
    output wire         [9:0]  upload_read_pixel,
    input  logic signed [7:0]  upload_read_data
);
    typedef enum logic [2:0] {IDLE, ISSUE, DRAIN, LOAD_CONV2, FC_ISSUE, FC_DRAIN, ARGMAX} state_t;
    state_t state;

    // Raster order of tiles, then TL, TR, BL, BR within each tile.
    // Each Conv2 group visits its unpooled border before starting this walk.
    localparam logic [7:0] LAST_TILE = 8'd224;
    logic [2:0] selected_image;
    logic selected_upload;
    logic [3:0] tile_row, tile_col;
    logic [7:0] tile_index;
    logic [1:0] position;
    logic [1:0] kernel_row, kernel_col;
    logic [5:0] tap;
    logic layer2, group, border;
    logic [1:0] input_channel;
    logic [3:0] border_row, border_col;

    wire accept = !rst && state == IDLE && start && (image_id[7:3] == 0 || (UPLOAD_IMAGE && image_id == 8'd8));
    wire issue = !rst && state == ISSUE;
    localparam bit HAS_CONV2 = TWO_LAYERS || FULL_NETWORK;
    localparam logic [10:0] POOL2_BASE = 11'd900;
    localparam logic [8:0] FC_LAST_TAP = 9'd287;
    logic [8:0] fc_tap;
    wire fc_issue = FULL_NETWORK && !rst && state == FC_ISSUE;
    wire read_pool1 = issue && layer2;
    wire [4:0] pixel_row = (border ? {1'b0, border_row} : {tile_row, position[1]})
                         + {3'b0, kernel_row};
    wire [4:0] pixel_col = (border ? {1'b0, border_col} : {tile_col, position[0]})
                         + {3'b0, kernel_col};
    wire last_tap = tap == (layer2 ? 6'd35 : 6'd8);
    wire [6:0] weight_addr = {1'b0, tap} + (group ? 7'd36 : 7'd0);
    wire signed [7:0] ram_data;

    wire signed [7:0] image_data;
    wire signed [7:0] weight_lane [0:3];
    wire signed [31:0] bias;
    wire [16:0] multiplier;
    wire [5:0] shift;

    logic rom_valid, rom_first, rom_last, rom_from_bram;
    logic mac_valid, mac_first, mac_last;
    logic signed [7:0] mac_a, mac_w [0:3];
    wire signed [31:0] mac_acc [0:3];
    logic capture;

    typedef struct packed {
        logic fc;
        logic layer2;
        logic group;
        logic border;
        logic [7:0] tile;
        logic [1:0] position;
    } position_tag_t;

    typedef struct packed {
        logic fc;
        logic layer2;
        logic group;
        logic border;
        logic [7:0] tile;
        logic [1:0] position;
        logic [1:0] lane;
    } sample_tag_t;
    position_tag_t completed_tag, snapshot_tag;
    wire [7:0] completed_tile = completed_tag.tile;
    wire [1:0] completed_position = completed_tag.position;
    logic signed [31:0] snapshot [0:3];
    logic [1:0] bias_lane;
    logic serialize, bias_valid, bias_add_valid;
    sample_tag_t bias_tag, requant_in_tag;
    wire requant_in_valid = bias_add_valid && !requant_in_tag.fc;
    sample_tag_t requant_tags [0:3];
    sample_tag_t result_tag;
    assign result_tag = requant_tags[3];

    logic signed [31:0] biased_acc;
    wire requant_out_valid;
    wire signed [7:0] relu_result;
    logic signed [7:0] pool_max [0:3];

    wire signed [7:0] pooled = (result_tag.position == 0 ||
        relu_result > pool_max[result_tag.lane]) ? relu_result : pool_max[result_tag.lane];
    wire write_en = !rst && requant_out_valid && !result_tag.border && result_tag.position == 2'd3;
    wire [2:0] output_channel = {result_tag.group, result_tag.lane};
    logic [10:0] channel_base, pool1_read_base;
    always_comb begin
        case (input_channel)
            2'd0: pool1_read_base = 11'd0;
            2'd1: pool1_read_base = 11'd225;
            2'd2: pool1_read_base = 11'd450;
            2'd3: pool1_read_base = 11'd675;
        endcase
        if (result_tag.layer2) begin
            case (output_channel)
                3'd0: channel_base = 11'd900;
                3'd1: channel_base = 11'd936;
                3'd2: channel_base = 11'd972;
                3'd3: channel_base = 11'd1008;
                3'd4: channel_base = 11'd1044;
                3'd5: channel_base = 11'd1080;
                3'd6: channel_base = 11'd1116;
                3'd7: channel_base = 11'd1152;
            endcase
        end else begin
            case (result_tag.lane)
                2'd0: channel_base = 11'd0;
                2'd1: channel_base = 11'd225;
                2'd2: channel_base = 11'd450;
                2'd3: channel_base = 11'd675;
            endcase
        end
    end
    // Pool1 is channel-major with a 15-byte row stride (16*row - row).
    wire [10:0] pool1_read_addr = pool1_read_base + ({2'b0, pixel_row, 4'b0} - {6'b0, pixel_row})
                                + {6'b0, pixel_col};
    wire [10:0] write_addr = channel_base + {3'b0, result_tag.tile};
    wire last_pool1_write = write_en && !result_tag.layer2 &&
                            result_tag.tile == LAST_TILE && result_tag.lane == 2'd3;
    wire last_pool2_write = write_en && result_tag.layer2 &&
                            result_tag.tile == 8'd35 && output_channel == 3'd7;
    wire final_write = HAS_CONV2 ? last_pool2_write : last_pool1_write;
    wire publish = FULL_NETWORK && state == ARGMAX;
    logic [31:0] elapsed, completed_cycles;
    logic signed [31:0] fc_logit [0:3];
    wire [1:0] fc_prediction;
    cnn_argmax argmax (
        .score0(fc_logit[0]), .score1(fc_logit[1]),
        .score2(fc_logit[2]), .score3(fc_logit[3]), .prediction(fc_prediction)
    );
    assign cycle_count = FULL_NETWORK ? completed_cycles : elapsed;

    assign busy = state != IDLE;

    assign upload_read_en = UPLOAD_IMAGE && issue && !layer2 && selected_upload;
    assign upload_read_pixel = {pixel_row, pixel_col};

    image_roms images (
        .clk(clk), .int8_en(issue && !layer2), .int8_image_id(selected_image),
        .int8_pixel({pixel_row, pixel_col}), .int8_data(image_data),
        .gray_en(1'b0), .gray_image_id(3'd0), .gray_pixel(10'd0), .gray_data()
    );

    cnn_parameters_rom parameters_rom (
        .clk(clk), .weight_en(issue || fc_issue), .weight_layer({fc_issue, !fc_issue && layer2}),
        .weight_addr(fc_issue ? fc_tap : {2'b0, weight_addr}),
        .weight_lane(weight_lane),
        .bias_en(!rst && serialize), .bias_layer({snapshot_tag.fc, snapshot_tag.layer2}),
        .bias_addr({snapshot_tag.group, bias_lane}), .bias(bias),
        .requant_en(accept || (!rst && state == LOAD_CONV2)),
        .requant_layer(state == LOAD_CONV2), .multiplier(multiplier), .shift(shift)
    );

    mac_engine mac (
        .clk(clk), .rst(rst), .clr(mac_valid && mac_first), .en(mac_valid),
        .a(mac_a), .w(mac_w), .acc(mac_acc)
    );

    requantize requant (
        .clk(clk), .rst(rst), .in_valid(requant_in_valid), .accumulator(biased_acc),
        .multiplier(multiplier), .shift(shift), .relu(1'b1),
        .out_valid(requant_out_valid), .result(relu_result)
    );

    activation_bram activations (
        .clk(clk), .read_en(read_pool1 || fc_issue || (activation_read_en && (!HAS_CONV2 || !busy))),
        .read_addr(fc_issue ? POOL2_BASE + {2'b0, fc_tap} :
                   read_pool1 ? pool1_read_addr : activation_read_addr),
        .read_data(ram_data), .write_en(write_en), .write_addr(write_addr),
        .write_data(pooled)
    );
    assign activation_read_data = ram_data;

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            done <= 1'b0;
            error <= 1'b0;
            elapsed <= '0;
            layer2 <= 1'b0;
            group <= 1'b0;
            border <= 1'b0;
        end else begin
            done <= FULL_NETWORK ? publish : final_write;
            error <= state == IDLE && start && !accept;
            if (busy)
                elapsed <= elapsed + 32'd1;

            case (state)
                IDLE: if (accept) begin
                    selected_image <= image_id[2:0];
                    selected_upload <= UPLOAD_IMAGE && image_id[3];
                    tile_row <= '0;
                    tile_col <= '0;
                    tile_index <= '0;
                    position <= '0;
                    kernel_row <= '0;
                    kernel_col <= '0;
                    tap <= '0;
                    input_channel <= '0;
                    layer2 <= 1'b0;
                    group <= 1'b0;
                    border <= 1'b0;
                    elapsed <= '0;
                    state <= ISSUE;
                end
                ISSUE: begin
                    if (kernel_col == 2'd2) begin
                        kernel_col <= '0;
                        if (kernel_row == 2'd2) begin
                            kernel_row <= '0;
                            input_channel <= input_channel + 2'd1;
                        end else begin
                            kernel_row <= kernel_row + 2'd1;
                        end
                    end else begin
                        kernel_col <= kernel_col + 2'd1;
                    end

                    if (last_tap) begin
                        tap <= '0;
                        input_channel <= '0;
                        completed_tag <= {1'b0, layer2, group, border, tile_index, position};
                        if (border) begin
                            // Right column for rows 0–11, then all 13 bottom-row positions.
                            tile_index <= tile_index + 8'd1;
                            if (tile_index == 8'd24) begin
                                border <= 1'b0;
                                tile_index <= '0;
                            end else if (border_row != 4'd12) begin
                                border_row <= border_row + 4'd1;
                                if (border_row == 4'd11)
                                    border_col <= '0;
                            end else begin
                                border_col <= border_col + 4'd1;
                            end
                        end else begin
                            position <= position + 2'd1;
                            if (position == 2'd3) begin
                                tile_index <= tile_index + 8'd1;
                                if (tile_col == (layer2 ? 4'd5 : 4'd14)) begin
                                    tile_col <= '0;
                                    tile_row <= tile_row + 4'd1;
                                end else begin
                                    tile_col <= tile_col + 4'd1;
                                end
                                if (tile_index == (layer2 ? 8'd35 : LAST_TILE)) begin
                                    if (layer2 && !group) begin
                                        group <= 1'b1;
                                        border <= 1'b1;
                                        border_row <= '0;
                                        border_col <= 4'd12;
                                        tile_row <= '0;
                                        tile_index <= '0;
                                    end else begin
                                        state <= DRAIN;
                                    end
                                end
                            end
                        end
                    end else begin
                        tap <= tap + 6'd1;
                    end
                end
                DRAIN: begin
                    if (final_write) begin
                        fc_tap <= '0;
                        state <= FULL_NETWORK ? FC_ISSUE : IDLE;
                    end else if (HAS_CONV2 && last_pool1_write) begin
                        // Switch sources once all Pool1 bytes and Conv1 outputs have retired.
                        layer2 <= 1'b1;
                        border <= 1'b1;
                        border_row <= '0;
                        border_col <= 4'd12;
                        tile_row <= '0;
                        tile_col <= '0;
                        tile_index <= '0;
                        state <= LOAD_CONV2;
                    end
                end
                LOAD_CONV2: state <= ISSUE;
                FC_ISSUE: begin
                    if (fc_tap == FC_LAST_TAP) begin
                        completed_tag <= '{fc: 1'b1, default: '0};
                        state <= FC_DRAIN;
                    end else begin
                        fc_tap <= fc_tap + 9'd1;
                    end
                end
                FC_DRAIN: if (bias_add_valid && requant_in_tag.fc && requant_in_tag.lane == 2'd3)
                    state <= ARGMAX;
                ARGMAX: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end

    // Register the ROM outputs before the MAC. Capture the previous dot
    // product on the edge that loads the first product of the next position.
    always_ff @(posedge clk) begin
        rom_valid <= issue || fc_issue;
        rom_first <= fc_issue ? fc_tap == 0 : tap == 0;
        rom_last <= fc_issue ? fc_tap == FC_LAST_TAP : last_tap;
        rom_from_bram <= fc_issue || layer2;
        mac_valid <= !rst && rom_valid;
        mac_first <= rom_first;
        mac_last <= rom_last;
        capture <= !rst && mac_valid && mac_last;
        mac_a <= rom_from_bram ? ram_data : (UPLOAD_IMAGE && selected_upload) ? upload_read_data : image_data;
        for (int lane = 0; lane < 4; lane++)
            mac_w[lane] <= weight_lane[lane];

        if (capture) begin
            for (int lane = 0; lane < 4; lane++)
                snapshot[lane] <= mac_acc[lane];
            snapshot_tag <= completed_tag;
        end

        if (rst) begin
            serialize <= 1'b0;
            bias_valid <= 1'b0;
            bias_add_valid <= 1'b0;
        end else begin
            if (capture) begin
                serialize <= 1'b1;
                bias_lane <= '0;
            end else if (serialize) begin
                bias_lane <= bias_lane + 2'd1;
                serialize <= bias_lane != 2'd3;
            end
            bias_valid <= serialize;
            bias_add_valid <= bias_valid;
        end

        // Four synchronous bias reads and four adds finish before the next
        // snapshot. The tag follows the corresponding lane through the add.
        bias_tag <= {snapshot_tag, bias_lane};
        biased_acc <= snapshot[bias_tag.lane] + bias;
        requant_in_tag <= bias_tag;

        requant_tags[0] <= requant_in_tag;
        for (int stage = 1; stage < 4; stage++)
            requant_tags[stage] <= requant_tags[stage-1];

        if (!rst && requant_out_valid && !result_tag.border)
            pool_max[result_tag.lane] <= pooled;
    end

    // Capture all four bias-added logits before comparing and publishing them.
    always_ff @(posedge clk) begin
        if (rst) begin
            completed_cycles <= '0;
            prediction <= '0;
            for (int lane = 0; lane < 4; lane++)
                logit[lane] <= '0;
        end else begin
            if (bias_add_valid && requant_in_tag.fc)
                fc_logit[requant_in_tag.lane] <= biased_acc;
            if (publish) begin
                completed_cycles <= elapsed + 32'd1;
                prediction <= fc_prediction;
                for (int lane = 0; lane < 4; lane++)
                    logit[lane] <= fc_logit[lane];
            end
        end
    end
endmodule
