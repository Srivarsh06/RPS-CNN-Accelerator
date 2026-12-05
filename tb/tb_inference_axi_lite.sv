`timescale 1ns/1ps
module tb_inference_axi_lite;
    logic aclk = 0;
    always #5 aclk = ~aclk;
    logic aresetn = 0;
    logic [11:0] s_axi_awaddr, s_axi_araddr;
    logic [2:0] s_axi_awprot = 0, s_axi_arprot = 0;
    logic s_axi_awvalid = 0, s_axi_wvalid = 0, s_axi_arvalid = 0;
    logic s_axi_bready = 0, s_axi_rready = 0;
    logic [31:0] s_axi_wdata;
    logic [3:0] s_axi_wstrb;
    wire s_axi_awready, s_axi_wready, s_axi_arready, s_axi_bvalid, s_axi_rvalid;
    wire [1:0] s_axi_bresp, s_axi_rresp;
    wire [31:0] s_axi_rdata;
    wire core_start;
    wire [2:0] core_image_id;
    logic mock_pending, release_result = 0, fail_result = 0;
    logic [2:0] mock_id;
    wire core_done = mock_pending && release_result && !fail_result;
    wire core_error = mock_pending && release_result && fail_result;
    wire [1:0] core_prediction = mock_id[1:0];
    wire signed [31:0] core_logit [0:3];

    localparam logic [1:0] OKAY = 0, SLVERR = 2;
    integer edge_number = 0, start_edge = 0, starts = 0, completions = 0;
    logic [31:0] expected_cycles;

    inference_axi_lite dut (.core_upload(), .upload_int8_we(), .upload_gray_we(),
        .upload_word(), .upload_data(), .upload_strb(), .*);

    function automatic logic signed [31:0] mock_logit(input logic [2:0] id, input int lane);
        return 32'sd100 * $signed({29'd0, id}) - 32'sd550 + lane * 32'sd13;
    endfunction

    for (genvar lane = 0; lane < 4; lane++) begin : mock_outputs
        assign core_logit[lane] = mock_logit(mock_id, lane);
    end

    always @(posedge aclk) begin
        edge_number++;
        if (!aresetn) begin
            mock_pending <= 0;
            mock_id <= 0;
        end else begin
            if (core_start) begin
                if (mock_pending)
                    $fatal(1, "Start issued while mock was active");
                mock_pending <= 1;
                mock_id <= core_image_id;
                starts++;
                start_edge = edge_number;
            end
            if (core_done || core_error) begin
                mock_pending <= 0;
                completions++;
                expected_cycles <= 32'(edge_number - start_edge);
            end
        end
    end

    task automatic address(input logic [11:0] addr);
        s_axi_awaddr = addr;
        s_axi_awvalid = 1;
        do @(posedge aclk); while (!s_axi_awready);
        @(negedge aclk);
        s_axi_awvalid = 0;
        s_axi_awaddr = '1;
    endtask

    task automatic data(input logic [31:0] value, input logic [3:0] strobe);
        s_axi_wdata = value;
        s_axi_wstrb = strobe;
        s_axi_wvalid = 1;
        do @(posedge aclk); while (!s_axi_wready);
        @(negedge aclk);
        s_axi_wvalid = 0;
        s_axi_wdata = '1;
        s_axi_wstrb = 0;
    endtask

    task automatic response(input logic [1:0] expected, input int hold_cycles);
        while (!s_axi_bvalid) @(negedge aclk);
        repeat (hold_cycles + 1) begin
            if (s_axi_bvalid !== 1'b1 || s_axi_bresp !== expected ||
                s_axi_awready !== 1'b0 || s_axi_wready !== 1'b0)
                $fatal(1, "Unexpected or unstable write response");
            @(negedge aclk);
        end
        s_axi_bready = 1;
        @(negedge aclk);
        s_axi_bready = 0;
        if (s_axi_bvalid)
            $fatal(1, "Write response did not retire");
    endtask

    task automatic write_reg(input logic [11:0] addr, input logic [31:0] value,
                             input logic [3:0] strobe = 4'hf,
                             input logic [1:0] resp = OKAY, input int order = 0);
        case (order)
            1: begin
                address(addr);
                repeat (3) @(negedge aclk);
                if (s_axi_bvalid || s_axi_awready || !s_axi_wready)
                    $fatal(1, "AW-first transaction did not wait for W");
                data(value, strobe);
            end
            2: begin
                data(value, strobe);
                repeat (3) @(negedge aclk);
                if (s_axi_bvalid || s_axi_wready || !s_axi_awready)
                    $fatal(1, "W-first transaction did not wait for AW");
                address(addr);
            end
            default: fork
                address(addr);
                data(value, strobe);
            join
        endcase
        response(resp, order);
    endtask

    task automatic request_read(input logic [11:0] addr);
        s_axi_araddr = addr;
        s_axi_arvalid = 1;
        do @(posedge aclk); while (!s_axi_arready);
        @(negedge aclk);
        s_axi_arvalid = 0;
        s_axi_araddr = '1;
    endtask

    task automatic read_response(input logic [31:0] value, input logic [1:0] resp);
        repeat (3) begin
            if (s_axi_rvalid !== 1'b1 || s_axi_rresp !== resp ||
                s_axi_rdata !== value || s_axi_arready !== 1'b0)
                $fatal(1, "Unexpected or unstable read: got %h/%b expected %h/%b",
                       s_axi_rdata, s_axi_rresp, value, resp);
            @(negedge aclk);
        end
        s_axi_rready = 1;
        @(negedge aclk);
        s_axi_rready = 0;
        if (s_axi_rvalid)
            $fatal(1, "Read response did not retire");
    endtask

    task automatic read_reg(input logic [11:0] addr, input logic [31:0] value,
                            input logic [1:0] resp = OKAY);
        request_read(addr);
        read_response(value, resp);
    endtask

    task automatic check_results(input logic [2:0] id, input logic [31:0] cycles);
        read_reg('h0c, {30'd0, id[1:0]});
        for (int lane = 0; lane < 4; lane++)
            read_reg(12'('h10 + 4*lane), 32'(mock_logit(id, lane)));
        read_reg('h20, cycles);
    endtask

    initial begin
        logic [31:0] first_cycles;
        repeat (2) @(negedge aclk);
        aresetn = 1;
        read_reg('h04, 0);
        read_reg('h08, 0);
        for (int i = 3; i <= 8; i++)
            read_reg(12'(4*i), 0);
        read_reg('h00, 0, SLVERR);
        read_reg('h09, 0, SLVERR);
        read_reg('h104, 0, SLVERR);
        write_reg('h0c, 0, 4'hf, SLVERR);
        write_reg('h05, 0, 4'hf, SLVERR);
        write_reg('h108, 0, 4'hf, SLVERR);
        write_reg('h08, 'hffffff05, 4'h1, OKAY, 1);
        write_reg('h08, 3, 4'he, OKAY, 2);
        read_reg('h08, 5);
        write_reg('h00, 1, 4'he);
        read_reg('h04, 0);
        write_reg('h08, 8);
        write_reg('h00, 1);
        read_reg('h04, 4);
        if (starts != 0)
            $fatal(1, "Out-of-range request reached mock");
        write_reg('h04, 4, 4'h0);
        read_reg('h04, 4);
        write_reg('h04, 4);
        read_reg('h04, 0);

        write_reg('h08, 3);
        write_reg('h00, 1, 4'hf, OKAY, 2);
        read_reg('h04, 1);
        write_reg('h08, 6);
        write_reg('h00, 1);
        read_reg('h08, 3);
        if (starts != 1 || mock_id != 3)
            $fatal(1, "Active inference was overwritten");
        request_read('h04);
        // Commit W1C on the same edge as the mock's completion.
        fork
            address('h04);
            data(6, 4'h1);
        join
        release_result = 1;
        @(negedge aclk);
        release_result = 0;
        first_cycles = expected_cycles;
        response(OKAY, 2);
        read_response(1, OKAY);
        read_reg('h04, 2);
        check_results(3, first_cycles);
        write_reg('h04, 2, 4'he);
        read_reg('h04, 2);
        write_reg('h04, 2);
        read_reg('h04, 0);
        check_results(3, first_cycles);

        write_reg('h08, 6);
        write_reg('h00, 1);
        read_reg('h04, 1);
        check_results(3, first_cycles);
        fail_result = 1;
        release_result = 1;
        @(negedge aclk);
        release_result = 0;
        fail_result = 0;
        read_reg('h04, 6);
        check_results(6, expected_cycles);

        write_reg('h00, 1);
        read_reg('h04, 1);
        check_results(6, expected_cycles);
        release_result = 1;
        @(negedge aclk);
        release_result = 0;
        read_reg('h04, 2);
        check_results(6, expected_cycles);
        if (starts != 3 || completions != 3)
            $fatal(1, "Unexpected accepted start or completion count");

        // Reset with inference active, a stalled read, and an AW-only write.
        write_reg('h00, 1);
        request_read('h04);
        address('h08);
        aresetn = 0;
        repeat (2) @(negedge aclk);
        if (s_axi_rvalid || s_axi_bvalid || core_start || mock_pending)
            $fatal(1, "Reset left an outstanding response or active mock");
        aresetn = 1;
        data(7, 4'h1);
        repeat (2) @(negedge aclk);
        if (s_axi_bvalid)
            $fatal(1, "Old AW was paired with new W after reset");
        address('h08);
        response(OKAY, 1);
        read_reg('h08, 7);
        read_reg('h04, 0);
        for (int i = 3; i <= 8; i++)
            read_reg(12'(4*i), 0);
        $display("PASS: AXI4-Lite transactions, stalled responses, %0d completions and active reset",
                 completions);
        $finish;
    end

    initial begin
        #50000;
        $fatal(1, "AXI test timed out");
    end
endmodule
