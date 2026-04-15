// Input Buffer Module
// Stores 28×28 = 784 pixels
// Uses BRAM or distributed RAM
module input_buffer(
    input  wire        clk,
    input  wire        rst_n,
    input  wire [7:0]  data_in,      // Write data
    input  wire        wr_en,        // Write enable
    input  wire [9:0]  wr_addr,      // Write address (0-783)
    input  wire [9:0]  rd_addr,      // Read address (0-783)
    output reg  [7:0]  data_out      // Read data
);

    // Memory array: 784 × 8-bit
    reg [7:0] buffer [0:783];
    
    // 【核心修复】：加载真实的测试图像数据
    integer i;
    initial begin
        // 1. 已注释：不再使用全黑背景清零
        // for (i = 0; i < 784; i = i + 1) begin
        //     buffer[i] = 8'd0;
        // end
        
        // 2. 已开启：在仿真第 0 秒瞬间将 Python 生成的真实手写数字载入 RAM
        $readmemh("../../../../../../../verilog_weights/test_image.txt", buffer);
    end
    
    // Write operation (only when not in reset and write enable)
    always @(posedge clk) begin
        if (rst_n && wr_en) begin
            buffer[wr_addr] <= data_in;
        end
    end
    
    // Read operation (combinational for better performance)
    always @(*) begin
        data_out = buffer[rd_addr];
    end

endmodule