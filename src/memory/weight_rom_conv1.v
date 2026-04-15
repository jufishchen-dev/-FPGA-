// Conv1 Layer Weight ROM
// Stores 150 weights (6 channels × 1 input × 5×5 kernel)
// Format: 8-bit signed Q1.7
module weight_rom_conv1(
    input  wire [7:0]  addr,         // Address (0-149)
    output reg  [7:0]  data_out      // Weight data (Q1.7)
);

    // ROM memory array
    reg [7:0] rom [0:149];
    
    // Weights live at repo_root/verilog_weights/ (not under phase2_fpga).
    // Vivado xsim cwd is typically .../sim_1/behav/xsim -> seven levels up to My_AI_Project.
    initial begin
        $readmemh("../../../../../../../verilog_weights/conv1_weights.txt", rom);
    end
    
    // Read operation (combinational)
    always @(*) begin
        data_out = rom[addr];
    end

endmodule