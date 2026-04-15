// UART Receiver Module
// Standard UART: 8N1 (8 data bits, no parity, 1 stop bit)
// Baud rate: 115200 @ 100MHz (configurable via BAUD_DIV parameter)
module uart_rx(
    input  wire        clk,          // System clock (100MHz)
    input  wire        rst_n,        // Reset (active low)
    input  wire        uart_rx,      // UART serial input
    output reg  [7:0]  data_out,     // Received byte
    output reg         data_valid,   // Data valid pulse (1 cycle)
    output wire        frame_error   // 1 for one cycle if stop bit invalid
);

    // 100MHz: period 10ns -> 115200 baud => 1e8/115200 ≈ 868 clocks per bit
    parameter BAUD_DIV = 868;

    reg [15:0] baud_counter;
    reg [3:0]  bit_counter;
    reg [1:0]  rx_sync;
    reg        rx_state;
    wire       rx_bit;
    reg [7:0]  rx_shift;
    reg        frame_err_pulse;

    assign frame_error = frame_err_pulse;

    // Synchronize RX input (async -> sync domain)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_sync <= 2'b11;
        end else begin
            rx_sync <= {rx_sync[0], uart_rx};
        end
    end

    assign rx_bit = rx_sync[1];

    parameter IDLE    = 1'b0;
    parameter RECEIVE = 1'b1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_state     <= IDLE;
            baud_counter <= 16'd0;
            bit_counter  <= 4'd0;
            rx_shift     <= 8'd0;
            data_out     <= 8'd0;
            data_valid   <= 1'b0;
            frame_err_pulse <= 1'b0;
        end else begin
            data_valid      <= 1'b0;
            frame_err_pulse <= 1'b0;

            case (rx_state)
                IDLE: begin
                    if (!rx_bit) begin // Start bit (low)
                        rx_state     <= RECEIVE;
                        baud_counter <= BAUD_DIV / 2; // Mid of start bit
                        bit_counter  <= 4'd0;
                    end
                end

                RECEIVE: begin
                    if (baud_counter > 16'd0) begin
                        baud_counter <= baud_counter - 1'b1;
                    end else begin
                        baud_counter <= BAUD_DIV;

                        if (bit_counter == 4'd0) begin
                            if (rx_bit == 1'b1) begin
                                rx_state <= IDLE; // False start
                            end else begin
                                bit_counter <= bit_counter + 1'b1;
                            end
                        end else if (bit_counter <= 4'd8) begin
                            rx_shift    <= {rx_bit, rx_shift[7:1]};
                            bit_counter <= bit_counter + 1'b1;
                        end else begin
                            if (rx_bit == 1'b1) begin
                                data_out   <= rx_shift;
                                data_valid <= 1'b1;
                            end else begin
                                frame_err_pulse <= 1'b1;
                            end
                            rx_state <= IDLE;
                        end
                    end
                end

                default: rx_state <= IDLE;
            endcase
        end
    end

endmodule
