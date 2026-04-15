// Conv1 Layer Bias ROM
// Stores 6 bias values
// Format: 16-bit signed Q5.11
module bias_rom_conv1(
    input  wire [2:0]  addr,         // Address (0-5)
    output reg  [15:0] data_out      // Bias data (Q5.11)
);

    // ROM memory array
    reg [15:0] rom [0:5];
    
    // Same path rules as weight_rom_conv1 (repo_root/verilog_weights).
    initial begin
        $readmemh("../../../../../../../verilog_weights/conv1_bias.txt", rom);
    end
    
    // Read operation (combinational)
    always @(*) begin
        data_out = rom[addr];
    end

endmodule