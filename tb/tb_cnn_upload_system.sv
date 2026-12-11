`timescale 1ns/1ps
// cnn_upload_system over AXI4-Lite: each of the eight exported images is uploaded through
// the INT8 window and run as image 8; its logits and prediction must equal the stored-image
// results in expected_logits.mem. Also checks a stored-image run, byte-strobe writes, the
// grayscale display port, SLVERR for window writes while busy, and ERROR for ID 9.
module tb_cnn_upload_system #(parameter int CONV1_CHANNELS = 8, parameter int CONV2_CHANNELS = 16);
    // Conv1 + switch + Conv2 + FC + argmax, as in tb_two_layer_cnn
    localparam int CNN_CYCLES = (CONV1_CHANNELS / 4) * 8100 + 13 + 1
                              + (CONV2_CHANNELS / 4) * 169 * 9 * CONV1_CHANNELS + 13
                              + CONV2_CHANNELS * 36 + 9 + 1;
    logic aclk = 0, aresetn = 0;
    always #5 aclk = ~aclk;
    logic pix_clk = 0;
    always #20 pix_clk = ~pix_clk;

    logic [11:0] s_axi_awaddr = '0, s_axi_araddr = '0;
    logic [2:0]  s_axi_awprot = '0, s_axi_arprot = '0;
    logic        s_axi_awvalid = 0, s_axi_wvalid = 0, s_axi_bready = 0, s_axi_arvalid = 0, s_axi_rready = 0;
    logic [31:0] s_axi_wdata = '0;
    logic [3:0]  s_axi_wstrb = '0;
    logic        s_axi_awready, s_axi_wready, s_axi_bvalid, s_axi_arready, s_axi_rvalid;
    logic [1:0]  s_axi_bresp, s_axi_rresp;
    logic [31:0] s_axi_rdata;

    logic        busy, result_valid;
    logic [3:0]  result_id;
    logic [1:0]  prediction;
    logic [31:0] cycle_count;
    logic [9:0]  pix_addr = '0;
    logic [7:0]  pix_gray;

    cnn_upload_system #(.CONV1_CHANNELS(CONV1_CHANNELS), .CONV2_CHANNELS(CONV2_CHANNELS)) dut (.*);

    logic [7:0]  int8_mem [0:8191];
    logic [7:0]  gray_mem [0:8191];
    logic [31:0] expected_logits [0:31];
    logic [7:0]  expected_pred [0:7];
    initial begin
        $readmemh("images_int8.mem", int8_mem);
        $readmemh("images_gray.mem", gray_mem);
        $readmemh("expected_logits.mem", expected_logits);
        $readmemh("expected_prediction.mem", expected_pred);
    end

    int errors = 0;
    task automatic fail(input string msg);
        errors++;
        if (errors <= 15) $display("ERROR: %s", msg);
    endtask

    task automatic axi_write(input logic [11:0] addr, input logic [31:0] data, input logic [3:0] strb,
                             output logic [1:0] resp);
        @(negedge aclk);
        s_axi_awaddr = addr; s_axi_awvalid = 1;
        s_axi_wdata = data;  s_axi_wstrb = strb; s_axi_wvalid = 1;
        s_axi_bready = 1;
        fork
            begin do @(posedge aclk); while (!s_axi_awready); @(negedge aclk); s_axi_awvalid = 0; end
            begin do @(posedge aclk); while (!s_axi_wready);  @(negedge aclk); s_axi_wvalid = 0; end
        join
        while (!s_axi_bvalid) @(negedge aclk);
        resp = s_axi_bresp;
        @(posedge aclk); @(negedge aclk);
        s_axi_bready = 0;
    endtask

    task automatic axi_read(input logic [11:0] addr, output logic [31:0] data, output logic [1:0] resp);
        @(negedge aclk);
        s_axi_araddr = addr; s_axi_arvalid = 1; s_axi_rready = 1;
        do @(posedge aclk); while (!s_axi_arready);
        @(negedge aclk); s_axi_arvalid = 0;
        while (!s_axi_rvalid) @(negedge aclk);
        data = s_axi_rdata; resp = s_axi_rresp;
        @(posedge aclk); @(negedge aclk);
        s_axi_rready = 0;
    endtask

    task automatic write_ok(input logic [11:0] addr, input logic [31:0] data);
        logic [1:0] resp;
        axi_write(addr, data, 4'hF, resp);
        if (resp !== 2'b00) fail($sformatf("write 0x%03h got response %0d", addr, resp));
    endtask

    task automatic upload(input int id);
        for (int w = 0; w < 256; w++) begin
            write_ok(12'h400 + 12'(4*w), {int8_mem[id*1024+4*w+3], int8_mem[id*1024+4*w+2],
                                          int8_mem[id*1024+4*w+1], int8_mem[id*1024+4*w]});
            write_ok(12'h800 + 12'(4*w), {gray_mem[id*1024+4*w+3], gray_mem[id*1024+4*w+2],
                                          gray_mem[id*1024+4*w+1], gray_mem[id*1024+4*w]});
        end
    endtask

    // Select an image, start, wait for DONE, and check every published result.
    task automatic run_and_check(input int image_id, input int expect_as);
        logic [31:0] data;
        logic [1:0] resp;
        write_ok(12'h008, image_id);
        write_ok(12'h000, 32'h1);
        do axi_read(12'h004, data, resp); while (!data[1]);
        if (data[2]) fail($sformatf("ERROR set running image %0d", image_id));
        axi_read(12'h00C, data, resp);
        if (data[1:0] !== expected_pred[expect_as][1:0])
            fail($sformatf("image %0d as %0d: prediction %0d, expected %0d", image_id, expect_as, data[1:0], expected_pred[expect_as]));
        for (int c = 0; c < 4; c++) begin
            axi_read(12'h010 + 12'(4*c), data, resp);
            if (data !== expected_logits[expect_as*4+c])
                fail($sformatf("image %0d as %0d: logit %0d = %0d, expected %0d", image_id, expect_as, c, $signed(data), $signed(expected_logits[expect_as*4+c])));
        end
        if (result_id != image_id || prediction != expected_pred[expect_as][1:0] || cycle_count != CNN_CYCLES)
            fail($sformatf("display outputs: id %0d pred %0d cycles %0d", result_id, prediction, cycle_count));
        write_ok(12'h004, 32'h2);   // clear DONE
        $display("image %0d (data of %0d): class %0d, logits match", image_id, expect_as, prediction);
    endtask

    initial begin
        logic [31:0] data;
        logic [1:0] resp;

        repeat (5) @(posedge aclk); #1 aresetn = 1;

        // Uploaded image path, bit-exact against the stored-image results
        for (int id = 0; id < 8; id++) begin
            upload(id);
            run_and_check(8, id);
        end
        // Stored image path still works with uploads enabled
        run_and_check(3, 3);

        // Display port returns the uploaded (image 7) grayscale pixels
        for (int p = 0; p < 1024; p += 37) begin
            @(negedge pix_clk); pix_addr = 10'(p);
            @(negedge pix_clk);
            if (pix_gray !== gray_mem[7*1024+p]) fail($sformatf("display pixel %0d = %0d, expected %0d", p, pix_gray, gray_mem[7*1024+p]));
        end

        // Byte strobes: change only lane 2 of INT8 word 0, run, and restore
        axi_write(12'h400, 32'h00550000, 4'b0100, resp);
        if (resp !== 2'b00) fail("byte-strobe write rejected");
        if (dut.int8_ram[0] !== {int8_mem[7*1024+3], 8'h55, int8_mem[7*1024+1], int8_mem[7*1024]})
            fail($sformatf("byte-strobe write wrote %08h", dut.int8_ram[0]));
        write_ok(12'h400, {int8_mem[7*1024+3], int8_mem[7*1024+2], int8_mem[7*1024+1], int8_mem[7*1024]});

        // Window writes while busy are rejected and leave the RAM unchanged
        write_ok(12'h008, 32'd8);
        write_ok(12'h000, 32'h1);
        axi_write(12'h404, 32'hDEADBEEF, 4'hF, resp);
        if (resp !== 2'b10) fail("window write while busy not rejected");
        if (dut.int8_ram[1] === 32'hDEADBEEF) fail("window write while busy changed the RAM");
        do axi_read(12'h004, data, resp); while (!data[1]);
        write_ok(12'h004, 32'h2);

        // ID 9 is invalid even with uploads enabled
        write_ok(12'h008, 32'd9);
        write_ok(12'h000, 32'h1);
        axi_read(12'h004, data, resp);
        if (!data[2] || data[0]) fail($sformatf("ID 9: status %03b, expected ERROR and idle", data[2:0]));

        if (errors == 0) $display("PASS: uploaded images match stored-image logits; windows, strobes, busy and ID checks pass");
        else             $fatal(1, "FAIL: %0d cnn_upload_system errors", errors);
        $finish;
    end
endmodule
