// UART Transmitter Module
// Standard UART: 8N1
// Baud rate: 115200
module uart_tx(
    input  wire        clk,
    input  wire        rst_n,
    input  wire [7:0]  data_in,      // Data to send
    input  wire        send_en,      // Send enable (pulse)
    output reg         uart_tx,      // UART serial output
    output wire        tx_busy       // Transmitter busy flag
);

    parameter BAUD_DIV = 868; // 100MHz / 115200 ≈ 868
    
    reg [15:0] baud_counter;
    reg [3:0]  bit_counter;
    reg [7:0]  tx_shift;
    reg        tx_state;
    reg        send_reg;
    
    parameter IDLE = 1'b0;
    parameter TRANSMIT = 1'b1;
    
    assign tx_busy = (tx_state == TRANSMIT);
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tx_state <= IDLE;
            uart_tx <= 1'b1; // Idle high
            baud_counter <= 16'd0;
            bit_counter <= 4'd0;
            tx_shift <= 8'd0;
            send_reg <= 1'b0;
        end else begin
            send_reg <= send_en;
            
            case (tx_state)
                IDLE: begin
                    uart_tx <= 1'b1;
                    if (send_en && !send_reg) begin // Rising edge
                        tx_state <= TRANSMIT;
                        tx_shift <= data_in;
                        bit_counter <= 4'd0;
                        baud_counter <= BAUD_DIV;
                        uart_tx <= 1'b0; // Start bit
                    end
                end
                
                TRANSMIT: begin
                    baud_counter <= baud_counter - 1'b1;
                    
                    if (baud_counter == 16'd0) begin
                        baud_counter <= BAUD_DIV;
                        
                        if (bit_counter < 4'd8) begin
                            // Transmit data bits (LSB first)
                            uart_tx <= tx_shift[0];
                            tx_shift <= {1'b0, tx_shift[7:1]};
                            bit_counter <= bit_counter + 1'b1;
                        end else begin
                            // Transmit stop bit
                            uart_tx <= 1'b1;
                            tx_state <= IDLE;
                        end
                    end
                end
            endcase
        end
    end

endmodule

