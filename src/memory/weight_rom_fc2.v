// FC2 Layer Weight ROM — 84 × NUM_CLASSES (default 369) = 30996
`timescale 1ns / 1ps

module weight_rom_fc2(
    input  wire [14:0] addr,
    output reg  [7:0]  data_out
);

    // 84 * 369 = 30996 weights, indices 0..30995
    reg [7:0] rom [0:30995];

    initial begin
        $readmemh("../../../../../../../verilog_weights/fc2_weights.txt", rom);
    end

    always @(*) begin
        data_out = rom[addr];
    end

endmodule
