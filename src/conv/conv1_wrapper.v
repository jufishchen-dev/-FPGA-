// Conv1 Layer Wrapper
// conv2d_core (int32 MAC sum) -> (M,R) requant -> +bias -> ReLU -> int16 stream to pool
`timescale 1ns / 1ps

module conv1_wrapper(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [7:0]  pixel_in,
    input  wire [31:0] m_conv,
    input  wire [7:0]  r_conv,
    output wire [9:0]  pixel_addr,
    output wire        done,
    output wire        out_valid,
    output wire [15:0] feature_out,
    output wire [12:0] feature_addr
);

    wire [7:0] weight;
    wire [7:0] weight_addr;
    weight_rom_conv1 weight_rom (
        .addr(weight_addr),
        .data_out(weight)
    );

    wire [15:0] bias;
    wire [2:0] bias_addr;
    wire [12:0] conv_addr;
    wire [31:0] conv_accum;
    wire        conv_out_valid;

    assign bias_addr = conv_addr / 13'd576;

    bias_rom_conv1 bias_rom (
        .addr(bias_addr),
        .data_out(bias)
    );

    wire        conv_done;
    conv2d_core conv_core (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .pixel_in(pixel_in),
        .pixel_addr(pixel_addr),
        .weight(weight),
        .weight_addr(weight_addr),
        .weight_valid(1'b1),
        .done(conv_done),
        .out_valid(conv_out_valid),
        .feature_out(conv_accum),
        .feature_addr(conv_addr)
    );

    wire signed [63:0] rq_mult = $signed(conv_accum) * $signed(m_conv);
    wire signed [31:0] rq_scaled = rq_mult >>> r_conv;

    function automatic [15:0] sat16_32;
        input signed [31:0] x;
        begin
            if (x > 32'sd32767)
                sat16_32 = 16'sd32767;
            else if (x < -32'sd32768)
                sat16_32 = -16'sd32768;
            else
                sat16_32 = x[15:0];
        end
    endfunction

    wire signed [31:0] biased32 = $signed(sat16_32(rq_scaled)) + $signed(bias);
    wire [15:0] relu_in = sat16_32(biased32);

    wire [15:0] relu_out;
    relu relu_inst (
        .data_in(relu_in),
        .data_out(relu_out)
    );

    assign done       = conv_done;
    assign out_valid  = conv_out_valid;
    assign feature_out = relu_out;
    assign feature_addr = conv_addr;
endmodule
