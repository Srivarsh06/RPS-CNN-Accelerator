`timescale 1ns/1ps
// Board-side command logic for the HDMI demo. Runs full_cnn on the image selected by
// the switches: once after reset, whenever the selection changes, and on each press
// of the run button. Results are latched with the image ID they belong to.
module demo_control (
    input  logic        clk,
    input  logic        rst,
    input  logic [2:0]  sw,               // raw switches: image ID 0-7
    input  logic        run_btn,          // raw button: re-run the current image

    // full_cnn command and result ports
    output logic        start,
    output logic [7:0]  image_id,
    input  logic        busy,
    input  logic        done,
    input  logic        error,
    input  logic [1:0]  core_prediction,
    input  logic [31:0] core_cycle_count,

    // Last completed inference
    output logic        result_valid,
    output logic [2:0]  result_id,
    output logic [1:0]  prediction,
    output logic [31:0] cycle_count,
    output logic [15:0] run_count
);
    logic [2:0] sw_meta, sw_sync;
    logic [2:0] btn_sync;
    always_ff @(posedge clk) begin
        sw_meta  <= sw;
        sw_sync  <= sw_meta;
        btn_sync <= {btn_sync[1:0], run_btn};
    end
    wire btn_rise = btn_sync[1] && !btn_sync[2];

    logic have_run, rerun, waiting;
    wire  want_run = !have_run || sw_sync != image_id[2:0] || rerun || btn_rise;

    always_ff @(posedge clk) begin
        if (rst) begin
            start <= 1'b0;
            image_id <= '0;
            have_run <= 1'b0;
            rerun <= 1'b0;
            waiting <= 1'b0;
            result_valid <= 1'b0;
            result_id <= '0;
            prediction <= '0;
            cycle_count <= '0;
            run_count <= '0;
        end else begin
            start <= 1'b0;
            if (btn_rise) rerun <= 1'b1;   // remember a press that arrives mid-inference

            // waiting covers the cycle between our start pulse and busy rising
            if (!waiting && !busy && want_run) begin
                start <= 1'b1;
                image_id <= {5'd0, sw_sync};
                have_run <= 1'b1;
                rerun <= 1'b0;
                waiting <= 1'b1;
            end

            if (waiting && (done || error)) begin
                waiting <= 1'b0;
                if (done) begin
                    result_valid <= 1'b1;
                    result_id <= image_id[2:0];
                    prediction <= core_prediction;
                    cycle_count <= core_cycle_count;
                    run_count <= run_count + 1;
                end
            end
        end
    end
endmodule
