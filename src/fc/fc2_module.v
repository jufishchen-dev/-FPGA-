`timescale 1ns / 1ps
// FC2: 84 → 369 logits (Route B requant in fc_layer)
module fc2_module(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [31:0] m_fc2,
    input  wire [7:0]  r_fc2,
    input  wire [15:0] load_data,
    input  wire [6:0]  load_addr,
    input  wire        load_valid,
    output wire        done,
    output wire        result_valid,
    output wire [15:0] result_out,
    output wire [8:0]  class_idx
);

    localparam N_CLASS = 369;

    reg [15:0] buffer [0:83];
    wire [6:0] fc2_read_addr;
    wire [8:0] fc2_out_idx;
    wire [15:0] fc2_feature_in;

    assign fc2_feature_in = buffer[fc2_read_addr];

    always @(posedge clk) begin
        if (rst_n && load_valid)
            buffer[load_addr] <= load_data;
    end

    wire [7:0] weight;
    wire [14:0] weight_addr;
    assign weight_addr = fc2_out_idx * 10'd84 + fc2_read_addr;

    weight_rom_fc2 weight_rom (
        .addr(weight_addr),
        .data_out(weight)
    );

    wire [15:0] bias;
    wire [8:0] bias_addr;
    assign bias_addr = fc2_out_idx;

    bias_rom_fc2 bias_rom (
        .addr(bias_addr),
        .data_out(bias)
    );

    wire fc_result_valid;
    fc_layer #(
        .IN_COUNT(84),
        .OUT_COUNT(N_CLASS),
        .DWIDTH(7),
        .OWIDTH(9)
    ) fc_inst (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .feature_in(fc2_feature_in),
        .weight(weight),
        .weight_valid(1'b1),
        .bias(bias),
        .requant_m(m_fc2),
        .requant_r(r_fc2),
        .done(done),
        .result_valid(fc_result_valid),
        .result_out(result_out),
        .neuron_idx(class_idx),
        .input_idx_out(fc2_read_addr),
        .output_idx_out(fc2_out_idx)
    );

    assign result_valid = fc_result_valid;
endmodule
