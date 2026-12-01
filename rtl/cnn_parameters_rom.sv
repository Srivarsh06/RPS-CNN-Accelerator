`timescale 1ns/1ps

module cnn_parameters_rom (
    input  logic               clk,
    input  logic               weight_en,
    input  logic        [1:0]  weight_layer,
    input  logic        [8:0]  weight_addr,
    output wire signed  [7:0]  weight_lane [0:3],
    input  logic               bias_en,
    input  logic        [1:0]  bias_layer,
    input  logic        [2:0]  bias_addr,
    output logic signed [31:0] bias,
    input  logic               requant_en,
    input  logic               requant_layer,
    output wire         [16:0] multiplier,
    output wire         [5:0]  shift
);
    // Layer encoding for weight and bias ports: 0 Conv1, 1 Conv2, 2 FC.
    wire [31:0] weight_words [0:2];
    wire [31:0] bias_words [0:2];
    wire [31:0] multiplier_word;
    wire [7:0] shift_word;
    logic [1:0] weight_bank, bias_bank;
    logic [31:0] weight_word;

    sync_model_rom #(.WIDTH(32), .DEPTH(9), .INIT_FILE("conv1_weights.mem")) conv1_weights (
        .clk(clk), .en(weight_en && weight_layer == 0), .addr(weight_addr[3:0]), .data(weight_words[0])
    );
    sync_model_rom #(.WIDTH(32), .DEPTH(72), .INIT_FILE("conv2_weights.mem")) conv2_weights (
        .clk(clk), .en(weight_en && weight_layer == 1), .addr(weight_addr[6:0]), .data(weight_words[1])
    );
    sync_model_rom #(.WIDTH(32), .DEPTH(288), .INIT_FILE("fc_weights.mem")) fc_weights (
        .clk(clk), .en(weight_en && weight_layer == 2), .addr(weight_addr), .data(weight_words[2])
    );

    sync_model_rom #(.WIDTH(32), .DEPTH(4), .INIT_FILE("conv1_biases.mem")) conv1_biases (
        .clk(clk), .en(bias_en && bias_layer == 0), .addr(bias_addr[1:0]), .data(bias_words[0])
    );
    sync_model_rom #(.WIDTH(32), .DEPTH(8), .INIT_FILE("conv2_biases.mem")) conv2_biases (
        .clk(clk), .en(bias_en && bias_layer == 1), .addr(bias_addr), .data(bias_words[1])
    );
    sync_model_rom #(.WIDTH(32), .DEPTH(4), .INIT_FILE("fc_biases.mem")) fc_biases (
        .clk(clk), .en(bias_en && bias_layer == 2), .addr(bias_addr[1:0]), .data(bias_words[2])
    );

    sync_model_rom #(.WIDTH(32), .DEPTH(2), .INIT_FILE("requant_multipliers.mem")) multipliers (
        .clk(clk), .en(requant_en), .addr(requant_layer), .data(multiplier_word)
    );
    sync_model_rom #(.WIDTH(8), .DEPTH(2), .INIT_FILE("requant_shifts.mem")) shifts (
        .clk(clk), .en(requant_en), .addr(requant_layer), .data(shift_word)
    );

    assign multiplier = multiplier_word[16:0];
    assign shift = shift_word[5:0];

    always_ff @(posedge clk) begin
        if (weight_en)
            weight_bank <= weight_layer;
        if (bias_en)
            bias_bank <= bias_layer;
    end

    always_comb begin
        case (weight_bank)
            2'd0: weight_word = weight_words[0];
            2'd1: weight_word = weight_words[1];
            2'd2: weight_word = weight_words[2];
            default: weight_word = '0;
        endcase
        case (bias_bank)
            2'd0: bias = $signed(bias_words[0]);
            2'd1: bias = $signed(bias_words[1]);
            2'd2: bias = $signed(bias_words[2]);
            default: bias = '0;
        endcase
    end

    for (genvar lane = 0; lane < 4; lane++) begin : lanes
        assign weight_lane[lane] = $signed(weight_word[31 - 8*lane -: 8]);
    end
endmodule
