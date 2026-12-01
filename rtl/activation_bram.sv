`timescale 1ns/1ps

// Single-clock simple dual-port RAM. Read/write concurrently at distinct addresses.
module activation_bram #(
    parameter integer ADDR_WIDTH = 11
) (
    input  logic                         clk,
    input  logic                         read_en,
    input  logic        [ADDR_WIDTH-1:0] read_addr,
    output logic signed [7:0]            read_data,
    input  logic                         write_en,
    input  logic        [ADDR_WIDTH-1:0] write_addr,
    input  logic signed [7:0]            write_data
);
    (* ram_style = "block" *) logic signed [7:0] contents [0:(1 << ADDR_WIDTH)-1];

    always_ff @(posedge clk) begin
        if (write_en)
            contents[write_addr] <= write_data;
        if (read_en)
            read_data <= contents[read_addr];
    end
endmodule
