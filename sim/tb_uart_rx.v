// Testbench for UART Receiver
`timescale 1ns / 1ps

module tb_uart_rx();

    reg clk;
    reg rst_n;
    reg uart_rx;
    wire [7:0] data_out;
    wire data_valid;
    wire frame_error;
    
    // Clock generation (100MHz)
    always begin
        clk = 1'b0;
        #5;
        clk = 1'b1;
        #5;
    end
    
    // Instantiate DUT
    uart_rx dut (
        .clk(clk),
        .rst_n(rst_n),
        .uart_rx(uart_rx),
        .data_out(data_out),
        .data_valid(data_valid),
        .frame_error(frame_error)
    );
    
    // UART bit timing (115200 bps)
    // Bit period = 1/115200 ≈ 8.68us ≈ 8680 ns at 100MHz
    // Half bit period for sampling
    parameter BIT_TIME = 8680;
    
    // Task to send UART byte
    task send_byte;
        input [7:0] data;
        integer i;
        begin
            uart_rx = 1'b0; // Start bit
            #BIT_TIME;
            
            for (i = 0; i < 8; i = i + 1) begin
                uart_rx = data[i]; // LSB first
                #BIT_TIME;
            end
            
            uart_rx = 1'b1; // Stop bit
            #BIT_TIME;
        end
    endtask
    
    // Test stimulus
    initial begin
        $dumpfile("tb_uart_rx.vcd");
        $dumpvars(0, tb_uart_rx);
        
        rst_n = 1'b0;
        uart_rx = 1'b1;
        
        #100;
        rst_n = 1'b1;
        #1000;
        
        // Send test byte: 0x55
        send_byte(8'h55);
        #10000;
        
        // Send test byte: 0xAA
        send_byte(8'hAA);
        #10000;
        
        $finish;
    end

endmodule

