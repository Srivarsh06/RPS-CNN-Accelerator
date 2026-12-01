`timescale 1ns/1ps
module tb_activation_bram;
    logic clk = 0;
    always #5 clk = ~clk;
    logic read_en = 0, write_en = 0;
    logic [10:0] read_addr, write_addr;
    logic signed [7:0] write_data;
    wire signed [7:0] read_data;

    activation_bram dut (.*);

    function automatic logic signed [7:0] pattern(input int addr);
        return 8'(addr ^ (addr >> 8) ^ (addr >> 4));
    endfunction

    initial begin
        @(negedge clk);
        write_en = 1;
        for (int i = 0; i < 2048; i++) begin
            write_addr = 11'(i);
            write_data = pattern(i);
            @(negedge clk);
        end
        write_en = 0;
        read_en = 1;
        for (int i = 0; i < 2048; i++) begin
            read_addr = 11'(i);
            #1;
            if (i > 0 && read_data !== pattern(i-1))
                $fatal(1, "Read output changed before the clock edge");
            @(negedge clk);
            if (read_data !== pattern(i))
                $fatal(1, "Activation mismatch at address %0d", i);
        end

        // Pool1 source and Pool2 destination share the physical RAM.
        write_en = 1;
        for (int i = 0; i < 288; i++) begin
            read_addr = 11'(i);
            write_addr = 11'(900+i);
            write_data = ~pattern(i);
            @(negedge clk);
            if (read_data !== pattern(i))
                $fatal(1, "Concurrent write disturbed source read %0d", i);
        end
        write_en = 0;
        for (int i = 0; i < 288; i++) begin
            read_addr = 11'(900+i);
            @(negedge clk);
            if (read_data !== ~pattern(i))
                $fatal(1, "Concurrent write not retained at destination %0d", i);
        end
        read_en = 0;
        read_addr = '0;
        repeat (3) @(negedge clk);
        if (read_data !== ~pattern(287))
            $fatal(1, "Disabled read did not hold its output");
        $display("PASS: 2048 read/write addresses and 288 simultaneous read/write pairs");
        $finish;
    end
endmodule
