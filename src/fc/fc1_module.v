`timescale 1ns / 1ps
// FC1 Module
// 864 inputs → 84 outputs; weight ROM split into 3 parts (0-24191, 24192-48383, 48384-72575)
module fc1_module(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [31:0] m_fc1,
    input  wire [7:0]  r_fc1,
    input  wire [15:0] feature_in,   // Input feature from pool_feat_ram[input_idx] (Q5.11)
    output wire [9:0]  mac_input_idx, // Drives read address of pool feature RAM (0-863)
    output wire        done,
    output wire        result_valid, // 1 when result_out/neuron_idx valid (for FC2 buffer load)
    output wire [15:0] result_out,   // Output result (Q5.11)
    output wire [6:0]  neuron_idx    // Neuron index (0-83)
);

    // Full weight index: output_idx * 864 + input_idx (0 to 72575)
    wire [6:0]  output_idx_out;
    wire [9:0]  input_idx_out;
    wire [16:0] weight_addr_full;
    assign weight_addr_full = output_idx_out * 10'd864 + input_idx_out;
    assign mac_input_idx    = input_idx_out;

    // Partition boundaries: 24192, 48384
    wire [7:0] weight_part0, weight_part1, weight_part2;
    wire [14:0] part0_addr, part1_addr, part2_addr;
    assign part0_addr = weight_addr_full[14:0];
    // 说明：Verilog-2001 不支持对表达式做片选 (expr)[14:0]；这里利用目标位宽自动截断
    assign part1_addr = (weight_addr_full - 17'd24192);
    assign part2_addr = (weight_addr_full - 17'd48384);

    weight_rom_fc1_part0 rom_part0 (
        .addr(part0_addr),
        .data_out(weight_part0)
    );
    weight_rom_fc1_part1 rom_part1 (
        .addr(part1_addr),
        .data_out(weight_part1)
    );
    weight_rom_fc1_part2 rom_part2 (
        .addr(part2_addr),
        .data_out(weight_part2)
    );

    // Select weight by partition
    wire [7:0] weight_selected;
    assign weight_selected = (weight_addr_full < 17'd24192) ? weight_part0 :
                            (weight_addr_full < 17'd48384) ? weight_part1 :
                            weight_part2;

    // Bias ROM
    wire [15:0] bias;
    wire [6:0] bias_addr;
    assign bias_addr = output_idx_out;
    bias_rom_fc1 bias_rom (
        .addr(bias_addr),
        .data_out(bias)
    );

    wire fc_result_valid;
    fc_layer #(
        .IN_COUNT(864),
        .OUT_COUNT(84),
        .DWIDTH(10),
        .OWIDTH(7)
    ) fc_inst (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .feature_in(feature_in),
        .weight(weight_selected),
        .weight_valid(1'b1),
        .bias(bias),
        .requant_m(m_fc1),
        .requant_r(r_fc1),
        .done(done),
        .result_valid(fc_result_valid),
        .result_out(result_out),
        .neuron_idx(neuron_idx),
        .input_idx_out(input_idx_out),
        .output_idx_out(output_idx_out)
    );

    assign result_valid = fc_result_valid;
endmodule
