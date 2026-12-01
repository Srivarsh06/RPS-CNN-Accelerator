`timescale 1ns/1ps

// Enabled synchronous read. An enabled address must be less than DEPTH.
module sync_model_rom #(
    parameter integer WIDTH = 8,
    parameter integer DEPTH = 8192,
    parameter integer ADDR_WIDTH = $clog2(DEPTH),
    parameter INIT_FILE = "images_int8.mem",
    parameter ROM_STYLE = "auto"
) (
    input  logic                  clk,
    input  logic                  en,
    input  logic [ADDR_WIDTH-1:0] addr,
    output logic [WIDTH-1:0]      data
);
    (* rom_style = ROM_STYLE *) logic [WIDTH-1:0] contents [0:DEPTH-1];

    initial $readmemh(INIT_FILE, contents);

    always_ff @(posedge clk)
        if (en)
            data <= contents[addr];
endmodule
