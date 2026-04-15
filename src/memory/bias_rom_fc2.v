// FC2 bias — 369 × int16
`timescale 1ns / 1ps

module bias_rom_fc2(
    input  wire [8:0]  addr,
    output reg  [15:0] data_out
);

    reg [15:0] rom [0:368];

    initial begin
        $readmemh("../../../../../../../verilog_weights/fc2_bias.txt", rom);
    end

    always @(*) begin
        data_out = rom[addr];
    end

endmodule
