// Route B: per-layer (M, R) requantization constants for wide MAC + >>> R
// File: ../../../../../../../verilog_weights/requant_params.txt
// Format: 6 lines 32-bit hex — M_conv, R_conv, M_fc1, R_fc1, M_fc2, R_fc2
// Only low 8 bits of R_* words are used.
`timescale 1ns / 1ps

module requant_params(
    output wire [31:0] m_conv,
    output wire [7:0]  r_conv,
    output wire [31:0] m_fc1,
    output wire [7:0]  r_fc1,
    output wire [31:0] m_fc2,
    output wire [7:0]  r_fc2
);

    reg [31:0] rom [0:5];

    initial begin
        $readmemh("../../../../../../../verilog_weights/requant_params.txt", rom);
    end

    assign m_conv = rom[0];
    assign r_conv = rom[1][7:0];
    assign m_fc1  = rom[2];
    assign r_fc1  = rom[3][7:0];
    assign m_fc2  = rom[4];
    assign r_fc2  = rom[5][7:0];

endmodule
