`timescale 1ns/1ps
module tb_model_memories;
    logic clk = 0;
    always #5 clk = ~clk;
    logic int8_en = 0, gray_en = 0, weight_en = 0, bias_en = 0, requant_en = 0;
    logic [2:0] int8_image_id, gray_image_id;
    logic [9:0] int8_pixel, gray_pixel;
    wire signed [7:0] int8_data;
    wire [7:0] gray_data;
    logic [1:0] weight_layer, bias_layer;
    logic [8:0] weight_addr;
    logic [2:0] bias_addr;
    logic requant_layer;
    wire signed [7:0] weight_lane [0:3];
    wire signed [31:0] bias;
    wire [16:0] multiplier;
    wire [5:0] shift;

    logic [7:0] ref_int8 [0:8191], ref_gray [0:8191];
    logic [31:0] ref_w1 [0:8], ref_w2 [0:71], ref_wfc [0:287];
    logic [31:0] ref_b1 [0:3], ref_b2 [0:7], ref_bfc [0:3];
    logic [31:0] ref_multiplier [0:1];
    logic [7:0] ref_shift [0:1];
    integer weight_count = 0;

    image_roms images (.*);
    cnn_parameters_rom params (.*);

    task automatic check_weight(input int bank, input int address, input logic [31:0] word);
        logic signed [7:0] lane_expected;
        weight_en = 1;
        weight_layer = 2'(bank);
        weight_addr = 9'(address);
        @(negedge clk);
        for (int lane = 0; lane < 4; lane++) begin
            lane_expected = 8'(word >> (8 * (3 - lane)));
            if ($isunknown(lane_expected) || weight_lane[lane] !== lane_expected ||
                (lane_expected < 0 && !(weight_lane[lane] < 0)))
                $fatal(1, "Weight bank %0d address %0d lane %0d mismatch", bank, address, lane);
        end
        weight_count++;
    endtask

    task automatic check_bias(input int bank, input int address, input logic [31:0] word);
        bias_en = 1;
        bias_layer = 2'(bank);
        bias_addr = 3'(address);
        @(negedge clk);
        if ($isunknown(word) || bias !== $signed(word))
            $fatal(1, "Bias bank %0d address %0d mismatch", bank, address);
    endtask

    initial begin
        $readmemh("images_int8.mem", ref_int8);
        $readmemh("images_gray.mem", ref_gray);
        $readmemh("conv1_weights.mem", ref_w1);
        $readmemh("conv2_weights.mem", ref_w2);
        $readmemh("fc_weights.mem", ref_wfc);
        $readmemh("conv1_biases.mem", ref_b1);
        $readmemh("conv2_biases.mem", ref_b2);
        $readmemh("fc_biases.mem", ref_bfc);
        $readmemh("requant_multipliers.mem", ref_multiplier);
        $readmemh("requant_shifts.mem", ref_shift);
        @(negedge clk);
        int8_en = 1;
        gray_en = 1;
        for (int i = 0; i < 8192; i++) begin
            int8_image_id = 3'(i / 1024);
            int8_pixel = 10'(i % 1024);
            gray_image_id = 3'(7 - i / 1024);
            gray_pixel = 10'(1023 - i % 1024);
            #1;
            if (i > 0 && (int8_data !== ref_int8[i-1] || gray_data !== ref_gray[8192-i]))
                $fatal(1, "Image ROM output changed before the sampling edge");
            @(negedge clk);
            if ($isunknown({ref_int8[i], ref_gray[8191-i]}) ||
                int8_data !== ref_int8[i] || gray_data !== ref_gray[8191-i])
                $fatal(1, "Image pair mismatch at flat index %0d", i);
        end
        int8_en = 0;
        gray_en = 0;
        int8_pixel = 10'd1;
        gray_pixel = 10'd1;
        for (int i = 0; i < 288; i++) begin
            if (i < 9) check_weight(0, i, ref_w1[i]);
            if (i < 72) check_weight(1, i, ref_w2[i]);
            check_weight(2, i, ref_wfc[i]);
        end
        weight_en = 0;
        weight_layer = 0;
        weight_addr = 0;
        for (int i = 0; i < 8; i++) begin
            if (i < 4) check_bias(0, i, ref_b1[i]);
            check_bias(1, i, ref_b2[i]);
            if (i < 4) check_bias(2, i, ref_bfc[i]);
        end
        bias_en = 0;
        bias_layer = 0;
        for (int i = 0; i < 2; i++) begin
            requant_en = 1;
            requant_layer = 1'(i);
            @(negedge clk);
            if ($isunknown({ref_multiplier[i], ref_shift[i]}) ||
                {15'b0, multiplier} !== ref_multiplier[i] || {2'b0, shift} !== ref_shift[i])
                $fatal(1, "Requantization constants mismatch at layer %0d", i);
        end
        requant_en = 0;
        requant_layer = 0;
        @(negedge clk);
        if (int8_data !== ref_int8[8191] || gray_data !== ref_gray[0] ||
            weight_lane[0] !== ref_wfc[287][31:24] || bias !== ref_b2[7] ||
            multiplier !== ref_multiplier[1][16:0] || shift !== ref_shift[1][5:0])
            $fatal(1, "A disabled ROM did not hold its output");
        $display("PASS: 16384 image bytes, %0d packed weights (all four lanes), 16 biases, 2 requant pairs",
                 weight_count);
        $finish;
    end
endmodule
