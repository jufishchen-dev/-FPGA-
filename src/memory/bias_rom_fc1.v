// FC1 Layer Bias ROM
// Stores 84 bias values
// Format: 16-bit signed Q5.11
module bias_rom_fc1(
    input  wire [6:0]  addr,         // Address (0-83)
    output reg  [15:0] data_out      // Bias data (Q5.11)
);

    // ROM memory array
    reg [15:0] rom [0:83];
    
    // Initialize ROM from file (path relative to Vivado xsim cwd: .../sim_1/behav/xsim)
    initial begin
        $readmemh("../../../../../../../verilog_weights/fc1_bias.txt", rom);
    end
    
    // Read operation (combinational)
    always @(*) begin
        data_out = rom[addr];
    end

endmodule

