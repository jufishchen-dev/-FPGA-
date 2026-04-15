// FC1 Layer Weight ROM - Partition 1
// Stores weights 24192-48383 (24,192 weights)
// Format: 8-bit signed Q1.7
module weight_rom_fc1_part1(
    input  wire [14:0] addr,         // Address (0-24191)
    output reg  [7:0]  data_out      // Weight data (Q1.7)
);

    // ROM memory array
    reg [7:0] rom [0:24191];
    
    // Initialize ROM from file (path relative to Vivado xsim cwd: .../sim_1/behav/xsim)
    initial begin
        $readmemh("../../../../../../../verilog_weights/fc1_weights_part1.txt", rom);
    end
    
    // Read operation (combinational)
    always @(*) begin
        data_out = rom[addr];
    end

endmodule

