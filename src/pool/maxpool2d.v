// MaxPooling 2D Module
// 2×2 max pooling with stride 2
// Input: 24×24×6 → Output: 12×12×6
module maxpool2d(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] feature_in,   // Input feature (Q5.11)
    input  wire [12:0] addr_in,      // Input address (0-3455)
    input  wire        data_valid,   // Data valid signal
    output reg         done,
    output reg  [15:0] pooled_out,   // Pooled output (Q5.11)
    output reg  [9:0]  addr_out,     // Output address (0-863)
    output reg         out_valid     // Output valid
);

    reg [2:0] state;
    reg [4:0] row, col;
    reg [2:0] channel;
    
    // 2×2 window buffer
    reg [15:0] window [0:3];
    reg [1:0] window_idx;
    
    parameter IDLE = 3'd0;
    parameter LOAD_WINDOW = 3'd1;
    parameter COMPARE = 3'd2;
    parameter STORE = 3'd3;
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            done <= 1'b0;
            row <= 5'd0;
            col <= 5'd0;
            channel <= 3'd0;
            window_idx <= 2'd0;
            pooled_out <= 16'd0;
            addr_out <= 10'd0;
            out_valid <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            
            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        state <= LOAD_WINDOW;
                        row <= 5'd0;
                        col <= 5'd0;
                        channel <= 3'd0;
                        window_idx <= 2'd0;
                    end
                end
                
                LOAD_WINDOW: begin
                    if (data_valid) begin
                        window[window_idx] <= feature_in;
                        if (window_idx == 2'd3) begin
                            state <= COMPARE;
                            window_idx <= 2'd0;
                        end else begin
                            window_idx <= window_idx + 1'b1;
                        end
                    end
                end
                
                COMPARE: begin
                    // Find maximum in 2×2 window
                    if ($signed(window[0]) >= $signed(window[1]) && 
                        $signed(window[0]) >= $signed(window[2]) && 
                        $signed(window[0]) >= $signed(window[3])) begin
                        pooled_out <= window[0];
                    end else if ($signed(window[1]) >= $signed(window[2]) && 
                               $signed(window[1]) >= $signed(window[3])) begin
                        pooled_out <= window[1];
                    end else if ($signed(window[2]) >= $signed(window[3])) begin
                        pooled_out <= window[2];
                    end else begin
                        pooled_out <= window[3];
                    end
                    
                    state <= STORE;
                end
                
                STORE: begin
                    addr_out <= (channel * 144) + (row * 12) + col; // 12×12 per channel
                    out_valid <= 1'b1;
                    
                    // Update coordinates
                    if (col == 5'd11) begin
                        col <= 5'd0;
                        if (row == 5'd11) begin
                            row <= 5'd0;
                            if (channel == 3'd5) begin
                                state <= IDLE;
                                done <= 1'b1;
                            end else begin
                                channel <= channel + 1'b1;
                                state <= LOAD_WINDOW;
                            end
                        end else begin
                            row <= row + 1'b1;
                            state <= LOAD_WINDOW;
                        end
                    end else begin
                        col <= col + 1'b1;
                        state <= LOAD_WINDOW;
                    end
                end
                
                default: state <= IDLE;
            endcase
        end
    end

endmodule

