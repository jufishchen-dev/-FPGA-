// Top-level testbench for CNN
`timescale 1ns / 1ps

module tb_cnn_top();

    reg clk;
    reg rst_n;
    reg uart_rx;
    wire uart_tx;
    wire [7:0] led;
    
    // Image data buffer loaded from hex file (test_image.txt)
    reg [7:0] image_mem [0:783]; // 784 pixels for 28x28 image
    
    // Clock generation (100MHz)
    always begin
        clk = 1'b0;
        #5;
        clk = 1'b1;
        #5;
    end
    
    // Instantiate DUT
    cnn_top dut (
        .clk(clk),
        .rst_n(rst_n),
        .uart_rx(uart_rx),
        .uart_tx(uart_tx),
        .led(led)
    );
    
    // UART bit timing (115200 bps)
    // Bit period = 100MHz / 115200 ≈ 868 clock cycles = 8680 ns
    parameter BIT_TIME = 8680;
    
    // Task to send UART byte
    task send_uart_byte;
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

    // Receive one UART byte from DUT TX (line idles high; DUT is transmitter)
    task recv_uart_byte;
        output [7:0] data;
        integer j;
        begin
            @(negedge uart_tx); // start bit
            #(BIT_TIME / 2);  // mid start
            for (j = 0; j < 8; j = j + 1) begin
                #BIT_TIME;
                data[j] = uart_tx;
            end
            #BIT_TIME; // stop bit
        end
    endtask
    
    // Task to send test image (784 bytes)
    // Now send pixels loaded from test_image.txt
    task send_test_image;
        integer i;
        begin
            $display("=== Starting to send test image (784 bytes) ===");
            for (i = 0; i < 784; i = i + 1) begin
                // Send pixel from preloaded image buffer
                send_uart_byte(image_mem[i]);
                if (i % 100 == 0) begin
                    $display("Sent %0d bytes", i);
                end
            end
            $display("=== Finished sending test image ===");
        end
    endtask
    
    // Monitor UART TX output (simple monitoring)
    always @(negedge uart_tx) begin
        $display("[%0t] UART TX: Start bit detected", $time);
    end
    
    always @(posedge uart_tx) begin
        if ($time > 1000) begin // Ignore initial transitions
            $display("[%0t] UART TX: Stop bit or idle", $time);
        end
    end
    
    // Test stimulus
    reg [7:0] rx_lo, rx_hi;
    reg [8:0] cls9;

    initial begin
        $dumpfile("tb_cnn_top.vcd");
        $dumpvars(0, tb_cnn_top);
        
        // Initialize
        rst_n = 1'b0;
        uart_rx = 1'b1;
        
        // Repo root verilog_weights/ (784 lines, one byte per line as hex)
        $display("=== Loading test image from hex file ===");
        $readmemh("../../../../../../../verilog_weights/test_image.txt", image_mem);
        
        $display("=== CNN Top Module Testbench ===");
        $display("Time: %0t - Initializing...", $time);
        
        // Reset
        #100;
        rst_n = 1'b1;
        #1000;
        
        $display("Time: %0t - Reset released, starting test...", $time);
        
        // Wait a bit for system to stabilize
        #10000;
        
        // Send test image data (784 bytes)
        send_test_image();
        
        // Capture 2-byte class (9b) from DUT UART TX (low 8 bits, then bit[8] in rx_hi[0])
        $display("Time: %0t - Waiting for UART result...", $time);
        recv_uart_byte(rx_lo);
        recv_uart_byte(rx_hi);
        cls9 = {rx_hi[0], rx_lo};
        $display(
            "Time: %0t - UART result: 9-bit class_index = %0d (lo=%02x hi=%02x)",
            $time, cls9, rx_lo, rx_hi
        );
        
        // Check LED outputs
        $display("Time: %0t - Final LED state: 0x%02h", $time, led);
        $display("  LED[0] (image_ready): %b", led[0]);
        $display("  LED[1] (conv1_done): %b", led[1]);
        $display("  LED[2] (fc2_done): %b", led[2]);
        $display("  LED[3] (argmax_done): %b", led[3]);
        $display("  LED[7:4] (class_index): %b", led[7:4]);
        
        $display("=== Test completed ===");
        #10000;
        $finish;
    end

endmodule
