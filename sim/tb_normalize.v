// Testbench for Normalization Module
`timescale 1ns / 1ps

module tb_normalize();

    reg [7:0] pixel_in;
    wire [7:0] pixel_out;
    
    // Instantiate DUT
    normalize dut (
        .pixel_in(pixel_in),
        .pixel_out(pixel_out)
    );
    
    // Test stimulus
    initial begin
        $dumpfile("tb_normalize.vcd");
        $dumpvars(0, tb_normalize);
        
        $display("=== Normalization Module Testbench ===");
        
        // Test case 1: Minimum value (0)
        pixel_in = 8'd0;
        #10;
        $display("Input: %0d (0x%02h) -> Output: %0d (0x%02h, signed: %0d)", 
                 pixel_in, pixel_in, pixel_out, pixel_out, $signed(pixel_out));
        
        // Test case 2: Middle value (128)
        pixel_in = 8'd128;
        #10;
        $display("Input: %0d (0x%02h) -> Output: %0d (0x%02h, signed: %0d)", 
                 pixel_in, pixel_in, pixel_out, pixel_out, $signed(pixel_out));
        
        // Test case 3: Maximum value (255)
        pixel_in = 8'd255;
        #10;
        $display("Input: %0d (0x%02h) -> Output: %0d (0x%02h, signed: %0d)", 
                 pixel_in, pixel_in, pixel_out, pixel_out, $signed(pixel_out));
        
        // Test case 4: Some edge cases
        pixel_in = 8'd64;
        #10;
        $display("Input: %0d (0x%02h) -> Output: %0d (0x%02h, signed: %0d)", 
                 pixel_in, pixel_in, pixel_out, pixel_out, $signed(pixel_out));
        
        pixel_in = 8'd192;
        #10;
        $display("Input: %0d (0x%02h) -> Output: %0d (0x%02h, signed: %0d)", 
                 pixel_in, pixel_in, pixel_out, pixel_out, $signed(pixel_out));
        
        $display("=== Test completed ===");
        #100;
        $finish;
    end

endmodule



