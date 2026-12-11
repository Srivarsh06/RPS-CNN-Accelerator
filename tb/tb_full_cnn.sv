`timescale 1ns/1ps

module tb_full_cnn #(parameter int CONV1_CHANNELS = 8, parameter int CONV2_CHANNELS = 16);
    tb_two_layer_cnn #(.FULL_NETWORK(1'b1), .CONV1_CHANNELS(CONV1_CHANNELS), .CONV2_CHANNELS(CONV2_CHANNELS)) regression ();
endmodule
