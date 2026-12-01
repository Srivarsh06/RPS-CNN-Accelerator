`timescale 1ns/1ps

module conv1_pool1 (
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
    output wire signed  [7:0]  activation_read_data
);
    typedef enum logic [1:0] {IDLE, ISSUE, DRAIN} state_t;
    state_t state;

    // Raster order of tiles, then TL, TR, BL, BR within each tile.
    localparam logic [7:0] LAST_TILE = 8'd224;
    logic [2:0] selected_image;
    logic [3:0] tile_row, tile_col;
    logic [7:0] tile_index;
    logic [1:0] position;
    logic [1:0] kernel_row, kernel_col;
    logic [3:0] tap;

    wire accept = !rst && state == IDLE && start && image_id[7:3] == 0;
    wire issue = !rst && state == ISSUE;
    wire [4:0] pixel_row = {tile_row, position[1]} + {3'b0, kernel_row};
    wire [4:0] pixel_col = {tile_col, position[0]} + {3'b0, kernel_col};

    wire signed [7:0] image_data;
    wire signed [7:0] weight_lane [0:3];
    wire signed [31:0] bias;
    wire [16:0] multiplier;
    wire [5:0] shift;

    logic rom_valid, rom_first, rom_last;
    logic mac_valid, mac_first, mac_last;
    logic signed [7:0] mac_a, mac_w [0:3];
    wire signed [31:0] mac_acc [0:3];
    logic capture;

    logic [7:0] completed_tile;
    logic [1:0] completed_position;
    logic signed [31:0] snapshot [0:3];
    logic [7:0] snapshot_tile;
    logic [1:0] snapshot_position, bias_lane;
    logic serialize, bias_valid, requant_in_valid;

    typedef struct packed {
        logic [7:0] tile;
        logic [1:0] position;
        logic [1:0] lane;
    } sample_tag_t;
    sample_tag_t bias_tag, requant_in_tag;
    sample_tag_t requant_tags [0:3];
    sample_tag_t result_tag;
    assign result_tag = requant_tags[3];

    logic signed [31:0] biased_acc;
    wire requant_out_valid;
    wire signed [7:0] relu_result;
    logic signed [7:0] pool_max [0:3];

    wire signed [7:0] pooled = (result_tag.position == 0 ||
        relu_result > pool_max[result_tag.lane]) ? relu_result : pool_max[result_tag.lane];
    wire write_en = !rst && requant_out_valid && result_tag.position == 2'd3;
    logic [9:0] channel_base;
    always_comb begin
        case (result_tag.lane)
            2'd0: channel_base = 10'd0;
            2'd1: channel_base = 10'd225;
            2'd2: channel_base = 10'd450;
            2'd3: channel_base = 10'd675;
            default: channel_base = '0;
        endcase
    end
    wire [10:0] write_addr = {1'b0, channel_base} + {3'b0, result_tag.tile};
    wire final_write = write_en && result_tag.tile == LAST_TILE && result_tag.lane == 2'd3;

    assign busy = state != IDLE;

    image_roms images (
        .clk(clk), .int8_en(issue), .int8_image_id(selected_image),
        .int8_pixel({pixel_row, pixel_col}), .int8_data(image_data),
        .gray_en(1'b0), .gray_image_id(3'd0), .gray_pixel(10'd0), .gray_data()
    );

    cnn_parameters_rom parameters_rom (
        .clk(clk), .weight_en(issue), .weight_layer(2'd0), .weight_addr({5'd0, tap}),
        .weight_lane(weight_lane),
        .bias_en(!rst && serialize), .bias_layer(2'd0), .bias_addr({1'b0, bias_lane}), .bias(bias),
        .requant_en(accept), .requant_layer(1'b0), .multiplier(multiplier), .shift(shift)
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
        .clk(clk), .read_en(activation_read_en), .read_addr(activation_read_addr),
        .read_data(activation_read_data), .write_en(write_en), .write_addr(write_addr),
        .write_data(pooled)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            done <= 1'b0;
            error <= 1'b0;
            cycle_count <= '0;
        end else begin
            done <= final_write;
            error <= state == IDLE && start && !accept;
            if (busy)
                cycle_count <= cycle_count + 32'd1;

            case (state)
                IDLE: if (accept) begin
                    selected_image <= image_id[2:0];
                    tile_row <= '0;
                    tile_col <= '0;
                    tile_index <= '0;
                    position <= '0;
                    kernel_row <= '0;
                    kernel_col <= '0;
                    tap <= '0;
                    cycle_count <= '0;
                    state <= ISSUE;
                end
                ISSUE: begin
                    if (kernel_col == 2'd2) begin
                        kernel_col <= '0;
                        kernel_row <= kernel_row + 2'd1;
                    end else begin
                        kernel_col <= kernel_col + 2'd1;
                    end

                    if (tap == 4'd8) begin
                        tap <= '0;
                        kernel_row <= '0;
                        completed_tile <= tile_index;
                        completed_position <= position;
                        position <= position + 2'd1;
                        if (position == 2'd3) begin
                            if (tile_index == LAST_TILE)
                                state <= DRAIN;
                            tile_index <= tile_index + 8'd1;
                            if (tile_col == 4'd14) begin
                                tile_col <= '0;
                                tile_row <= tile_row + 4'd1;
                            end else begin
                                tile_col <= tile_col + 4'd1;
                            end
                        end
                    end else begin
                        tap <= tap + 4'd1;
                    end
                end
                DRAIN: if (final_write)
                    state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end

    // Register the ROM outputs before the MAC. Capture the previous dot
    // product on the edge that loads the first product of the next position.
    always_ff @(posedge clk) begin
        rom_valid <= issue;
        rom_first <= tap == 0;
        rom_last <= tap == 8;
        mac_valid <= !rst && rom_valid;
        mac_first <= rom_first;
        mac_last <= rom_last;
        capture <= !rst && mac_valid && mac_last;
        mac_a <= image_data;
        for (int lane = 0; lane < 4; lane++)
            mac_w[lane] <= weight_lane[lane];

        if (capture) begin
            for (int lane = 0; lane < 4; lane++)
                snapshot[lane] <= mac_acc[lane];
            snapshot_tile <= completed_tile;
            snapshot_position <= completed_position;
        end

        if (rst) begin
            serialize <= 1'b0;
            bias_valid <= 1'b0;
            requant_in_valid <= 1'b0;
        end else begin
            if (capture) begin
                serialize <= 1'b1;
                bias_lane <= '0;
            end else if (serialize) begin
                bias_lane <= bias_lane + 2'd1;
                serialize <= bias_lane != 2'd3;
            end
            bias_valid <= serialize;
            requant_in_valid <= bias_valid;
        end

        // Four synchronous bias reads and four adds finish before the next
        // snapshot. The tag follows the corresponding lane through the add.
        bias_tag <= {snapshot_tile, snapshot_position, bias_lane};
        biased_acc <= snapshot[bias_tag.lane] + bias;
        requant_in_tag <= bias_tag;

        requant_tags[0] <= requant_in_tag;
        for (int stage = 1; stage < 4; stage++)
            requant_tags[stage] <= requant_tags[stage-1];

        if (!rst && requant_out_valid)
            pool_max[result_tag.lane] <= pooled;
    end
endmodule
