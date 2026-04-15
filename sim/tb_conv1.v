// Testbench for Conv1 layer
// DUT outputs pixel_addr (read address); TB provides pixel_in from a fake image buffer
`timescale 1ns / 1ps

module tb_conv1();

    reg clk;
    reg rst_n;
    reg start;
    reg [7:0] pixel_in;
    wire [9:0] pixel_addr;   // now output from DUT
    wire done;
    wire out_valid;
    wire [15:0] feature_out;
    wire [12:0] feature_addr;
    wire [31:0] m_conv = 32'h00000100;
    wire [7:0]  r_conv = 8'h0E;

    // Fake 28x28 image buffer: provide pixel_in at DUT's requested pixel_addr
    reg [7:0] image_buf [0:783];
    integer k;
    initial for (k = 0; k < 784; k = k + 1) image_buf[k] = 8'd128;  // default
    always @(*) pixel_in = image_buf[pixel_addr];

    // Clock generation
    always begin
        clk = 1'b0;
        #5;
        clk = 1'b1;
        #5;
    end

    // Instantiate DUT
    conv1_wrapper dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .pixel_in(pixel_in),
        .m_conv(m_conv),
        .r_conv(r_conv),
        .pixel_addr(pixel_addr),
        .done(done),
        .out_valid(out_valid),
        .feature_out(feature_out),
        .feature_addr(feature_addr)
    );

    // Test stimulus
    initial begin
        $dumpfile("tb_conv1.vcd");
        $dumpvars(0, tb_conv1);

        rst_n = 1'b0;
        start = 1'b0;

        #100;
        rst_n = 1'b1;
        #100;

        start = 1'b1;
        #10;
        start = 1'b0;

        wait(done);
        #100;

        $finish;
    end

endmodule
