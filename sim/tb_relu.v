// tb_relu.v — Vivado xsim 友好版（Verilog-2001）
// - 用时钟分段驱动，波形上有清晰“台阶”，便于观察
// - Objects/Waveform：右键 data_in、data_out -> Radix -> Signed Decimal
// - 有符号下 16'h8001 = -32767，ReLU 输出 0 为正确行为

`timescale 1ns / 1ps

module tb_relu;

    localparam CLK_HALF = 50;   // 周期 100ns
    reg clk;

    reg  signed [15:0] data_in;
    wire signed [15:0] data_out;

    integer errors;
    integer num_tests;

    initial clk = 1'b0;
    always #CLK_HALF clk = ~clk;

    relu dut (
        .data_in(data_in),
        .data_out(data_out)
    );

    function [15:0] f_expected;
        input signed [15:0] x;
        begin
            f_expected = x[15] ? 16'd0 : x;
        end
    endfunction

    task t_check;
        input [255:0] name;
        reg signed [15:0] exp;
        begin
            exp = f_expected(data_in);
            @(negedge clk);
            #(CLK_HALF / 2);
            if (data_out !== exp) begin
                $display("%t FAIL [%0s] in=%0d (0x%04h) expect=%0d got=%0d",
                    $time, name, data_in, data_in, exp, data_out);
                errors = errors + 1;
            end else begin
                $display("%t PASS [%0s] in=%0d -> out=%0d",
                    $time, name, data_in, data_out);
            end
        end
    endtask

    initial begin
        errors = 0;
        num_tests = 14;

        $display("=== tb_relu (Vivado xsim) ===");
        $display("Waveform: add tb_relu.clk, tb_relu.data_in, tb_relu.data_out (或 dut.*)");
        $display("Radix: Signed Decimal");

        @(posedge clk);
        #1;

        $display("--- positives ---");
        data_in = 16'd1;        @(posedge clk); t_check("pos +1");
        data_in = 16'd100;      @(posedge clk); t_check("pos +100");
        data_in = 16'd1000;     @(posedge clk); t_check("pos +1000");
        data_in = 16'd4096;     @(posedge clk); t_check("pos +4096");
        data_in = 16'd10000;    @(posedge clk); t_check("pos +10000");
        data_in = 16'd32767;    @(posedge clk); t_check("pos max");

        $display("--- zero ---");
        data_in = 16'd0;        @(posedge clk); t_check("zero");

        $display("--- negatives ---");
        data_in = -16'd1;       @(posedge clk); t_check("neg -1");
        data_in = -16'd100;     @(posedge clk); t_check("neg -100");
        data_in = -16'd1000;    @(posedge clk); t_check("neg -1000");
        data_in = -16'd4096;    @(posedge clk); t_check("neg -4096");
        data_in = -16'd10000;   @(posedge clk); t_check("neg -10000");
        data_in = 16'h8000;     @(posedge clk); t_check("neg min -32768");
        data_in = 16'h8001;     @(posedge clk); t_check("neg -32767");

        if (errors == 0)
            $display("=== All %0d tests PASSED ===", num_tests);
        else
            $display("=== FAILED: %0d error(s) ===", errors);

        #(CLK_HALF * 4);
        $finish;
    end

endmodule
